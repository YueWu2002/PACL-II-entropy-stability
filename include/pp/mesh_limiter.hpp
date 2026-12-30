#pragma once
#include "pp/patch.hpp"
#include "pp/spatial.hpp"
#include <memory>

namespace pp
{
// Fixed saved centre and original polynomial: one initial check, at most
// four retries with theta *= 0.6. Never scale the preceding candidate.
// original - original_mean is the high-order deviation before mean redistribution.
inline bool RepairCellScaling(Coefficients &u,const CellData &cell,
                              const std::vector<FacePoint> &boundary,const State &mean,
                              double theta,double epsilon,double gamma,
                              const Coefficients &original,const State &original_mean)
{
   if(original.size()!=u.size()) throw std::invalid_argument("scaling source layout mismatch");
   auto admissible=[&]()
   {
      auto check=[&](const mfem::Vector &shape)
      {
         const auto v=Evaluate(u,shape);
         return Finite(v)&&v[0]>=0.99*epsilon&&
            InternalEnergy(v)>=0.99*epsilon/(gamma-1);
      };
      for(const auto &q:cell.points) if(!check(q.shape)) return false;
      for(const auto &q:boundary) if(!check(q.shape)) return false;
      return true;
   };
   if(!Admissible(mean)||mean[0]<epsilon||InternalEnergy(mean)<epsilon/(gamma-1)) return false;
   const int nd=cell.mass.Height();
   for(int attempt=0;attempt<=4;++attempt)
   {
      for(int c=0;c<4;++c) for(int i=0;i<nd;++i)
         u[c*nd+i]=mean[c]+theta*(original[c*nd+i]-original_mean[c]);
      if(admissible()) return true;
      if(attempt==4) return false;
      theta*=0.6;
   }
   return false;
}
struct LimiterStats
{
   double min_patch_theta=1,min_cell_theta=1;
   int active_patches=0,active_cells=0;
};
// Serial complete-mesh path; never use on a partition as though its vertex
// patches were complete. Distributed reductions will use the same moments.
class SerialEulerLimiter
{
   struct Incident { int cell,hat; };
   double epsilon,gamma;
   std::vector<std::vector<Incident>> patches;
   std::vector<std::unique_ptr<CellData>> cells;
   std::vector<std::vector<FacePoint>> boundaries;
public:
   SerialEulerLimiter(mfem::Mesh &mesh,mfem::FiniteElementSpace &space,int p,double threshold=1e-13,double gas_gamma=1.4)
      :epsilon(threshold),gamma(gas_gamma)
   {
      if(!(threshold>0&&std::isfinite(threshold))) throw std::invalid_argument("invalid absolute positivity threshold");
      if(dynamic_cast<mfem::ParMesh *>(&mesh))
         throw std::invalid_argument("serial limiter cannot operate on partition patches");
      patches.resize(mesh.GetNV());
      for(int e=0;e<mesh.GetNE();++e)
      {
         auto &fe=*space.GetFE(e); auto &map=*mesh.GetElementTransformation(e);
         cells.push_back(std::make_unique<CellData>(fe,map,p));
         boundaries.push_back(CellBoundary(fe,map,p));
         mfem::Array<int> vertices; mesh.GetElementVertices(e,vertices);
         if(vertices.Size()!=cells.back()->hat_masses.Size()) throw std::logic_error("vertex/hat mismatch");
         for(int a=0;a<vertices.Size();++a) patches[vertices[a]].push_back({e,a});
      }
   }
   // Strong exception guarantee: raw/accepted state is untouched on failure.
   std::vector<Coefficients> Apply(const std::vector<Coefficients> &raw,
                                   PatchMethod method,LimiterStats &stats) const
   {
      if(raw.size()!=cells.size()) throw std::invalid_argument("cell count mismatch");
      stats=LimiterStats{};
      std::vector<State> old_means(cells.size()),new_means(cells.size());
      std::vector<std::vector<State>> samples(cells.size()),weighted(cells.size());
      for(std::size_t e=0;e<cells.size();++e)
      {
         const auto &cell=*cells[e]; const int nd=cell.mass.Height();
         if(raw[e].size()!=static_cast<std::size_t>(4*nd)) throw std::invalid_argument("coefficient count mismatch");
         weighted[e].resize(cell.hat_masses.Size());
         for(int c=0;c<4;++c) for(int i=0;i<nd;++i)
         {
            old_means[e][c]+=cell.mean_moments[i]*raw[e][c*nd+i]/cell.volume;
            for(int a=0;a<cell.hat_masses.Size();++a)
               weighted[e][a][c]+=cell.hat_moments(a,i)*raw[e][c*nd+i]/cell.hat_masses[a];
         }
         for(const auto &point:cell.points) samples[e].push_back(Evaluate(raw[e],point.shape));
      }
      // No original cell mean positivity is assumed here: patch admissibility
      // is what makes redistribution possible.
      for(const auto &patch:patches)
      {
         if(patch.empty()) continue;
         std::vector<PatchMember> members;
         for(auto member:patch)
            members.push_back({cells[member.cell]->hat_masses[member.hat],
                               weighted[member.cell][member.hat],samples[member.cell]});
         const auto limited=LimitPatch(members,method,epsilon,gamma);
         stats.min_patch_theta=std::min(stats.min_patch_theta,limited.theta);
         if(limited.theta<1) ++stats.active_patches;
         for(std::size_t a=0;a<patch.size();++a)
         {
            const auto member=patch[a]; const auto &cell=*cells[member.cell];
            for(int c=0;c<4;++c)
               new_means[member.cell][c]+=cell.hat_masses[member.hat]*limited.corrected_means[a][c]/cell.volume;
         }
      }
      auto result=raw;
      std::vector<double> scales(raw.size(),1);
      for(std::size_t e=0;e<cells.size();++e)
      {
         if(!Admissible(new_means[e])) throw std::domain_error("inadmissible redistributed mean");
         double theta=1;
         auto constrain=[&](const State &v)
         {
            const auto shifted=ShiftAndScale(v,old_means[e],new_means[e],1);
            theta=std::min(theta,EulerScaling(new_means[e],shifted,epsilon,gamma));
         };
         for(const auto &v:samples[e]) constrain(v);
         for(const auto &face:boundaries[e]) constrain(Evaluate(raw[e],face.shape));
         const int nd=cells[e]->mass.Height();
         for(int i=0;i<nd;++i)
         {
            State value{}; for(int c=0;c<4;++c) value[c]=raw[e][c*nd+i];
            value=ShiftAndScale(value,old_means[e],new_means[e],theta);
            for(int c=0;c<4;++c) result[e][c*nd+i]=value[c];
         }
         scales[e]=theta;
         stats.min_cell_theta=std::min(stats.min_cell_theta,theta);
         if(theta<1) ++stats.active_cells;
      }
      for(std::size_t e=0;e<result.size();++e)
      {
         if(!RepairCellScaling(result[e],*cells[e],boundaries[e],new_means[e],scales[e],epsilon,gamma,raw[e],old_means[e]))
            throw std::runtime_error("recursive Zhang-Shu repair failed; no time-step retry");
      }
      return result;
   }
};
}
