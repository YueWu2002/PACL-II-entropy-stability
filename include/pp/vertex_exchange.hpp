#pragma once
#include "mfem.hpp"
#include "pp/euler.hpp"
#include <vector>
#include <stdexcept>
namespace pp
{
// H1 degree-one dofs identify precisely the continuous vertex hats. Their
// communication groups include ranks that share only a vertex, not a face.
class VertexExchange
{
   mfem::H1_FECollection hats;
   mfem::ParFiniteElementSpace space;
   std::vector<int> vertex_dof;
public:
   explicit VertexExchange(mfem::ParMesh &mesh,int components=1):hats(1,mesh.Dimension()),space(&mesh,&hats,components)
   {
      for(int v=0;v<mesh.GetNV();++v)
      {
         mfem::Array<int> dofs;space.GetVertexDofs(v,dofs);
         if(dofs.Size()!=1||dofs[0]<0)throw std::logic_error("invalid vertex-hat dof");
         vertex_dof.push_back(dofs[0]);
      }
   }
   // Each local vertex value is a sum (or minimum) over locally owned cells.
   // Every participant receives the completed global patch reduction.
   void Reduce(std::vector<double> &values,bool minimum)
   {
      if(values.size()!=vertex_dof.size())throw std::invalid_argument("vertex array size mismatch");
      mfem::Vector local(space.GetVSize());local=minimum?1.0:0.0;
      for(std::size_t v=0;v<values.size();++v)local[vertex_dof[v]]=values[v];
      auto &comm=space.GroupComm();
      if(minimum)comm.Reduce<double>(local.GetData(),mfem::GroupCommunicator::Min<double>);
      else comm.Reduce<double>(local.GetData(),mfem::GroupCommunicator::Sum<double>);
      comm.Bcast<double>(local.GetData());
      for(std::size_t v=0;v<values.size();++v)values[v]=local[vertex_dof[v]];
   }
   template<std::size_t N>
   void Reduce(std::vector<std::array<double,N>> &values,bool minimum)
   {
      if(values.size()!=vertex_dof.size()||int(N)!=space.GetVDim())
         throw std::invalid_argument("vertex component count mismatch");
      mfem::Vector local(space.GetVSize());
      for(std::size_t v=0;v<values.size();++v)
         for(unsigned c=0;c<N;++c) local[space.DofToVDof(vertex_dof[v],c)]=values[v][c];
      auto &comm=space.GroupComm();
      if(minimum) comm.Reduce<double>(local.GetData(),mfem::GroupCommunicator::Min<double>);
      else comm.Reduce<double>(local.GetData(),mfem::GroupCommunicator::Sum<double>);
      comm.Bcast<double>(local.GetData());
      for(std::size_t v=0;v<values.size();++v)
         for(unsigned c=0;c<N;++c) values[v][c]=local[space.DofToVDof(vertex_dof[v],c)];
   }
   // Inputs contain only locally owned cell contributions, indexed by vertex.
   // All ranks complete communication before reporting a bad patch centre.
   bool PatchCentres(std::vector<double> masses,std::vector<State> moments,
                     std::vector<State> &centres,MPI_Comm communicator)
   {
      int valid=(masses.size()==vertex_dof.size()&&moments.size()==vertex_dof.size());
      int global=0;
      MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,communicator);
      if(!global) throw std::invalid_argument("distributed patch layout mismatch");
      Reduce(masses,false);
      for(int c=0;c<4;++c)
      {
         std::vector<double> component(moments.size());
         for(std::size_t v=0;v<moments.size();++v) component[v]=moments[v][c];
         Reduce(component,false);
         for(std::size_t v=0;v<moments.size();++v) moments[v][c]=component[v];
      }
      centres.assign(moments.size(),State{});
      valid=1;
      for(std::size_t v=0;v<moments.size();++v)
      {
         if(!(masses[v]>0)||!std::isfinite(masses[v])) { valid=0;continue; }
         for(int c=0;c<4;++c) centres[v][c]=moments[v][c]/masses[v];
         if(!Admissible(centres[v])) valid=0;
      }
      MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,communicator);
      return global!=0;
   }

   bool PatchCoefficients(const std::vector<State> &centres,
                          const std::vector<std::vector<State>> &targets,
                          std::vector<double> &theta,MPI_Comm communicator,
                          double epsilon=1e-13,double gamma=1.4)
   {
      int valid=centres.size()==vertex_dof.size()&&targets.size()==vertex_dof.size()
         &&epsilon>0&&std::isfinite(epsilon)&&gamma>1;
      int global=0;
      MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,communicator);
      if(!global) throw std::invalid_argument("distributed patch target layout mismatch");
      for(std::size_t v=0;v<centres.size();++v)
      {
         if(!Admissible(centres[v])||centres[v][0]<epsilon||
            InternalEnergy(centres[v])<epsilon/(gamma-1)) valid=0;
         for(const auto &u:targets[v]) if(!Finite(u)) valid=0;
      }
      MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,communicator);
      if(!global) return false;
      constexpr double inward=1-32*2.2204460492503131e-16;
      theta.assign(centres.size(),1);
      for(std::size_t v=0;v<centres.size();++v)
      {
         const auto &m=centres[v];
         for(const auto &u:targets[v]) if(u[0]<epsilon)
            theta[v]=std::min(theta[v],inward*(m[0]-epsilon)/(m[0]-u[0]));
      }
      Reduce(theta,true);
      std::vector<double> energy(centres.size(),1);
      for(std::size_t v=0;v<centres.size();++v)
      {
         if(theta[v]==0) continue;
         const double qm=InternalEnergy(centres[v]),floor=epsilon/(gamma-1);
         for(const auto &u:targets[v])
         {
            const double q=InternalEnergy(Blend(centres[v],u,theta[v]));
            if(!std::isfinite(q)) {valid=0;continue;}
            if(q<floor) energy[v]=std::min(energy[v],inward*(qm-floor)/(qm-q));
         }
      }
      MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,communicator);
      if(!global) return false;
      Reduce(energy,true);
      for(std::size_t v=0;v<theta.size();++v) theta[v]*=energy[v];
      return true;
   }

};
}
