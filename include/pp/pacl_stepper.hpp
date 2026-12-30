#pragma once
#include "pp/pacl_geometry.hpp"
#include "pp/pacl_physics.hpp"
#include "pp/vertex_exchange.hpp"
#include <memory>
#include <optional>

namespace pp::pacl
{
using Field=std::vector<Coefficients>;
using Budget=std::array<long double,2>;
using Boundary=std::function<std::optional<State>(const mfem::Vector &,const Normal &,double,const State &)>;
struct Family
{
   std::string name;
   std::vector<Entropy> entropies;
};
struct Trial
{
   Field state;
   State boundary{};
   long double boundary_patch_excess=-INFINITY;
   Budget entropy_boundary{},patch_excess{-INFINITY,-INFINITY};
   Budget max_cell_excess{-INFINITY,-INFINITY};
   std::string rejection;
};

inline Wide Line(const Wide &a,const Wide &b,long double t)
{
   if(t==0) return a;
   if(t==1) return b;
   Wide u;
   for(int c=0;c<4;++c) u[c]=a[c]+t*(b[c]-a[c]);
   return u;
}
template <typename Test> double FeasibleEnd(double lo,double hi,const Test &test)
{
   if(test(hi)) return hi;
   for(int i=0;i<65;++i)
   {
      const double mid=lo+(hi-lo)/2;
      if(mid==lo||mid==hi) break;
      if(test(mid)) lo=mid; else hi=mid;
   }
   return lo;
}

// Endpoint secant. A positive roundoff-size g(0) that
// passed the patch test has zero available margin when g(T) is positive.
inline double Secant(long double g0,long double gT,double T)
{
   if(!std::isfinite(g0)||!std::isfinite(gT)) throw std::domain_error("nonfinite secant input");
   if(gT<=0) return T;
   const long double margin=std::max(0.L,-g0);
   const long double result=T*(margin/(gT+margin));
   const double rounded=double(result);
   return rounded>result?std::nextafter(rounded,0.):rounded;
}

template <typename Test> double CheckedPhysical(double T,const Test &physical)
{
   if(physical(T)) return T;
   if(!physical(0)) throw std::runtime_error("physical scaling centre outside domain");
   return FeasibleEnd(0,T,physical);
}

inline double PhysicalEnd(const Physics &law,const Wide &a,const Wide &b)
{
   if(law.Domain(b)) return 1;
   const long double lower=law.euler?floor:law.lower;
   double T=Secant(lower-a[0],lower-b[0],1);
   if(law.euler)
   {
      T=CheckedPhysical(T,[&](double t){return Line(a,b,t)[0]>=floor;});
      T=Secant(floor-Pressure(a,law.gamma),floor-Pressure(Line(a,b,T),law.gamma),T);
   }
   else T=std::min(T,Secant(a[0]-law.upper,b[0]-law.upper,1));
   return CheckedPhysical(T,[&](double t){return law.Domain(Line(a,b,t));});
}

inline mfem::IntegrationRule LeftRadau3()
{
   mfem::IntegrationRule rule(3);
   const double r=std::sqrt(6.);
   rule.IntPoint(0).Set1w(0,1./9);
   rule.IntPoint(1).Set1w((6-r)/10,(16+r)/36);
   rule.IntPoint(2).Set1w((6+r)/10,(16-r)/36);
   return rule;
}
class Stepper
{
   mfem::ParMesh &mesh;
   const Physics &law;
   const std::vector<Cell> &cells;
   const std::vector<Face> &faces;
   EulerFaceExchange exchange;
   VertexExchange patches,patch_components;
   mfem::IntegrationRule time_rule=LeftRadau3();
   ADERTime ader{2,&time_rule,2};
   std::array<double,3> interpolation{};
   State CorrectorTrace(const std::array<State,3> &states) const
   {
      State value=states[0];
      for(int i=1;i<3;++i) for(int c=0;c<4;++c)
         value[c]+=interpolation[i]*(states[i][c]-states[0][c]);
      return value;
   }
   Boundary boundary;
   Method method;
   std::vector<double> patch_mass,boundary_vertex;

   bool All(bool yes) const
   {
      int value=yes;
      MPI_Allreduce(MPI_IN_PLACE,&value,1,MPI_INT,MPI_MIN,mesh.GetComm());
      return value!=0;
   }
   void ReduceWide(std::vector<long double> &values)
   {
      std::vector<double> high(values.size()),low(values.size());
      for(std::size_t a=0;a<values.size();++a)
      {
         high[a]=double(values[a]);
         low[a]=double(values[a]-high[a]);
      }
      patches.Reduce(high,false);
      patches.Reduce(low,false);
      for(std::size_t a=0;a<values.size();++a) values[a]=static_cast<long double>(high[a])+low[a];
   }
   static void Validate(const Physics &law,const State &state)
   {
      if(!Finite(state)||(law.euler&&state[0]<=0))
         throw std::domain_error("nonfinite predictor or nonpositive density");
   }
   Coefficients Local(const Cell &cell,const Coefficients &u) const
   {
      Coefficients load(u.size(),0);
      const auto base=cell.Anchor(u);
      for(const auto &q:cell.data.points)
      {
         const auto state=Narrow(EvaluateWide(u,q.shape));
         Validate(law,state);
         for(int d=0;d<mesh.Dimension();++d)
         {
            const Normal n={double(d==0),double(d==1)};
            const auto flux=law.Flux(state,n),base_flux=law.Flux(base,n);
            for(int c=0;c<4;++c)
               for(int j=0;j<q.shape.Size();++j)
                  load[c*q.shape.Size()+j]+=q.weight*q.gradient(j,d)*(flux[c]-base_flux[c]);
         }
      }
      for(const auto &f:cell.own_faces)
      {
         const auto state=Narrow(EvaluateWide(u,f.shape));
         Validate(law,state);
         auto flux=law.Flux(state,f.normal);
         const auto base_flux=law.Flux(base,f.normal);
         for(int c=0;c<4;++c) flux[c]-=base_flux[c];
         AddFaceLoad(load,f.shape,flux,f.weight,1);
      }
      return cell.Invert(load);
   }
   Prediction Predict(const Cell &cell,const Coefficients &u,double dt) const
   {
      auto local=[&](const Coefficients &v){return Local(cell,v);};
      auto validate=[&](const Coefficients &v)
      {
         for(const auto &q:cell.data.points) Validate(law,Narrow(EvaluateWide(v,q.shape)));
         for(const auto &f:cell.own_faces) Validate(law,Narrow(EvaluateWide(v,f.shape)));
      };
      if(method==Method::ADER) return ader.Predict(u,dt,local,validate);
      return CRK3(u,dt,local,validate);
   }
   // The endpoint correction vanishes at the left Radau nodes.
   // Heun gives dt*L1 = 3*(Y2-Y1), dt*L2 = 3/2*(Y3-Y1).
   std::array<Wide,3> EntropyStates(const std::array<State,3> &trace) const
   {
      std::array<Wide,3> values;
      for(int i=0;i<3;++i)
      {
         values[i]=Widen(trace[i]);
         if(method!=Method::SSP) continue;
         const long double s=time_rule.IntPoint(i).x;
         for(int c=0;c<4;++c)
         {
            const long double u=trace[0][c];
            const auto first=3*(trace[1][c]-u);
            const auto second=1.5L*(trace[2][c]-u);
            values[i][c]=u+s*(first+1.5L*s*(second-first));
         }
      }
      return values;
   }
   Budget Companion(const Family &family,const Wide &anchor,const std::array<Wide,3> &diag,
                    const State &conservative,const Normal &normal) const
   {
      const auto physical=law.Flux(Narrow(anchor),normal);
      Wide delta{};
      for(int c=0;c<4;++c) delta[c]=(long double)conservative[c]-physical[c];
      Budget out{};
      for(std::size_t l=0;l<family.entropies.size();++l)
         out[l]=EntropyFlux(law,family.entropies[l],anchor,normal);
      const auto at_anchor=out;
      for(int j=0;j<3;++j)
      {
         const double w=time_rule.IntPoint(j).weight;
         const auto flux=law.Flux(Narrow(diag[j]),normal);
         for(int c=0;c<4;++c) delta[c]-=w*((long double)flux[c]-physical[c]);
         for(std::size_t l=0;l<family.entropies.size();++l)
            out[l]+=w*(EntropyFlux(law,family.entropies[l],diag[j],normal)-at_anchor[l]);
      }
      for(std::size_t l=0;l<family.entropies.size();++l)
      {
         const auto gradient=EtaGradient(law,family.entropies[l],anchor);
         for(int c=0;c<4;++c) out[l]+=gradient[c]*delta[c];
         if(!std::isfinite(out[l])) throw std::domain_error("nonfinite companion entropy flux");
      }
      return out;
   }

public:
   Stepper(mfem::ParMesh &m,const mfem::FiniteElementCollection &fec,const Physics &p,
           const std::vector<Cell> &c,const std::vector<Face> &f,Boundary b,Method scheme)
      :mesh(m),law(p),cells(c),faces(f),exchange(m,fec),patches(m),patch_components(m,State{}.size()),
       boundary(std::move(b)),method(scheme),patch_mass(m.GetNV(),0)
   {
      for(int i=0;i<3;++i)
      {
         interpolation[i]=1;
         for(int j=0;j<3;++j) if(i!=j)
            interpolation[i]*=(2./3-time_rule.IntPoint(j).x)/(time_rule.IntPoint(i).x-time_rule.IntPoint(j).x);
      }
      for(const auto &cell:cells)
         for(int a=0;a<cell.vertices.Size();++a) patch_mass[cell.vertices[a]]+=cell.data.hat_masses[a];
      patches.Reduce(patch_mass,false);
      boundary_vertex.assign(m.GetNV(),0);
      mfem::Array<int> vertices;
      for(int b=0;b<m.GetNBE();++b)
      {
         m.GetBdrElementVertices(b,vertices);
         for(int a:vertices) boundary_vertex[a]=1;
      }
      patches.Reduce(boundary_vertex,false);
   }
   Trial Advance(const Field &old,const Family &family,double dt,double time=0)
   {
      Trial trial;
      const int dim=mesh.Dimension(),nv=mesh.GetNV();
      const auto nent=family.entropies.size();
      std::vector<Prediction> predictors;
      std::vector<std::vector<Budget>> moments;
      std::vector<Wide> anchors;
      std::vector<Budget> anchor_eta;
      std::vector<std::array<Budget,2>> anchor_flux;
      Field loads,raw;
      bool valid=true;
      try
      {
         for(std::size_t e=0;e<cells.size();++e)
         {
            const auto &cell=cells[e];
            const auto &u=old[e];
            const auto anchor=EvaluateWide(u,cell.data.points.front().shape);
            anchors.push_back(anchor);
            anchor_eta.emplace_back();
            anchor_flux.emplace_back();
            for(std::size_t l=0;l<nent;++l)
            {
               anchor_eta.back()[l]=Eta(law,family.entropies[l],anchor);
               for(int d=0;d<dim;++d)
                  anchor_flux.back()[d][l]=EntropyFlux(law,family.entropies[l],anchor,
                                                         {double(d==0),double(d==1)});
            }
            if(method!=Method::LW) predictors.push_back(Predict(cell,u,dt));
            moments.emplace_back(cell.vertices.Size());
            loads.emplace_back(u.size(),0);
            const int n=cell.data.mass.Height();
            for(std::size_t j=0;j<cell.volume.size();++j)
            {
               const auto &q=cell.data.points[j];
               const auto &shape=q.shape;
               TaylorState taylor{};
               if(method==Method::LW) taylor=cell.volume[j].Taylor(law,u);
               std::array<State,3> trace{};
               const auto at=EvaluateWide(u,shape);
               for(int i=0;i<3;++i)
               {
                  const auto state=method==Method::LW?taylor.At(dt*time_rule.IntPoint(i).x):
                     Narrow(EvaluateWide(predictors[e].states[i],shape));
                  trace[i]=state;
                  if(method==Method::LW) Validate(law,state);
               }
               auto diag=EntropyStates(trace);
               for(auto &w:diag) w=law.Project(w);
               for(std::size_t l=0;l<nent;++l)
               {
                  const auto difference=Eta(law,family.entropies[l],at)-anchor_eta[e][l];
                  for(int a=0;a<cell.vertices.Size();++a)
                     moments[e][a][l]+=q.weight*q.hats[a]*difference;
               }
               for(int d=0;d<dim;++d)
               {
                  const Normal normal={double(d==0),double(d==1)};
                  const auto base=law.Flux(Narrow(anchor),normal);
                  State flux=base;
                  if(method==Method::LW) flux=taylor.AverageFlux(law,d,dt);
                  else if(method==Method::ADER)
                  {
                     const auto second=CorrectorTrace(trace);
                     Validate(law,second);
                     const auto f0=law.Flux(trace[0],normal),f1=law.Flux(second,normal);
                     for(int c=0;c<4;++c) flux[c]+=.25*(f0[c]-base[c])+.75*(f1[c]-base[c]);
                  }
                  else
                     for(int i=0;i<3;++i)
                     {
                        if(predictors[e].weights[i]==0) continue;
                        const auto f=law.Flux(trace[i],normal);
                        for(int c=0;c<4;++c) flux[c]+=predictors[e].weights[i]*(f[c]-base[c]);
                     }
                  const auto entropy=Companion(family,at,diag,flux,normal);
                  for(int c=0;c<4;++c)
                     for(int k=0;k<n;++k) loads[e][c*n+k]+=q.weight*q.gradient(k,d)*(flux[c]-base[c]);
                  for(int a=0;a<cell.vertices.Size();++a)
                     for(std::size_t l=0;l<nent;++l)
                        moments[e][a][l]+=dt*q.weight*cell.hat_gradient[j][a][d]*(entropy[l]-anchor_flux[e][d][l]);
               }
            }
         }
      }
      catch(const std::domain_error &) { valid=false; }
      if(!All(valid)) { trial.rejection="predictor_or_volume_flux"; return trial; }

      exchange.Update(old);
      std::vector<Coefficients> ghost_old(faces.size());
      for(std::size_t f=0;f<faces.size();++f)
         if(faces[f].ghost>=0) ghost_old[f]=exchange.NeighbourCoefficients(faces[f].ghost);
      std::vector<std::array<State,3>> ghost_stages(faces.size());
      if(method!=Method::LW)
         for(int i=0;i<3;++i)
         {
            if(method==Method::SSP&&i==0)
            {
               // Heun starts at the exchanged old solution.
               for(std::size_t f=0;f<faces.size();++f)
                  if(faces[f].ghost>=0)
                     ghost_stages[f][0]=Narrow(EvaluateWide(ghost_old[f],faces[f].plus->shape));
               continue;
            }
            Field stage;
            stage.reserve(predictors.size());
            for(const auto &p:predictors) stage.push_back(p.states[i]);
            exchange.Update(stage);
            for(std::size_t f=0;f<faces.size();++f)
               if(faces[f].ghost>=0)
                  ghost_stages[f][i]=Narrow(EvaluateWide(exchange.NeighbourCoefficients(faces[f].ghost),
                                                         faces[f].plus->shape));
         }
      try
      {
         for(std::size_t j=0;j<faces.size();++j)
         {
            const auto &f=faces[j];
            const auto &ul=old[f.left];
            const bool exterior=f.right<0&&f.ghost<0;
            auto exterior_state=[&](const State &inside,double offset)
            {
               return boundary(f.location,f.normal,time+offset,inside).value_or(inside);
            };
            TaylorState lck{},rck{};
            if(method==Method::LW)
            {
               lck=f.minus.Taylor(law,ul);
               if(f.plus) rck=f.plus->Taylor(law,f.right>=0?old[f.right]:ghost_old[j]);
            }
            const auto left=EvaluateWide(ul,f.minus.shape);
            const auto right=f.plus?EvaluateWide(f.right>=0?old[f.right]:ghost_old[j],f.plus->shape):
               left;
            auto right_anchor=right;
            if(exterior)
               if(auto prescribed=boundary(f.location,f.normal,time,Narrow(left))) right_anchor=Widen(*prescribed);
            const auto anchor=Line(left,right_anchor,0.5);
            const auto base=law.Flux(Narrow(anchor),f.normal);
            State flux=base;
            std::array<State,3> left_trace{},right_trace{};
            auto add_flux=[&](const State &l,const State &r,double weight)
            {
               Validate(law,l); Validate(law,r);
               const auto value=law.HLL(l,r,f.normal);
               for(int c=0;c<4;++c) flux[c]+=weight*(value[c]-base[c]);
            };
            for(int i=0;i<3;++i)
            {
               const double t=dt*(method==Method::LW?time_rule.IntPoint(i).x:predictors[f.left].times[i]);
               const State l=method==Method::LW?lck.At(t):
                  Narrow(EvaluateWide(predictors[f.left].states[i],f.minus.shape));
               const State r=exterior?exterior_state(l,t):method==Method::LW?rck.At(t):
                  f.right>=0?Narrow(EvaluateWide(predictors[f.right].states[i],f.plus->shape)):ghost_stages[j][i];
               left_trace[i]=l; right_trace[i]=r;
               if(method!=Method::ADER)
               {
                  const double weight=method==Method::LW?time_rule.IntPoint(i).weight:predictors[f.left].weights[i];
                  if(weight!=0) add_flux(l,r,weight);
                  else { Validate(law,l); Validate(law,r); }
               }
            }
            if(method==Method::ADER)
            {
               add_flux(left_trace[0],right_trace[0],.25);
               const auto l=CorrectorTrace(left_trace);
               add_flux(l,exterior?exterior_state(l,dt*2./3):CorrectorTrace(right_trace),.75);
            }
            // Entropy face flux: both sides use the same conservative flux and normal.
            auto minus=EntropyStates(left_trace);
            auto plus=exterior?minus:EntropyStates(right_trace);
            for(int i=0;i<3;++i)
            {
               if(exterior) plus[i]=Widen(exterior_state(Narrow(minus[i]),dt*time_rule.IntPoint(i).x));
               minus[i]=law.Project(minus[i]);
               plus[i]=law.Project(plus[i]);
            }
            auto entropy=Companion(family,left,minus,flux,f.normal);
            const auto opposite=Companion(family,right_anchor,plus,flux,f.normal);
            for(std::size_t l=0;l<nent;++l) entropy[l]=(entropy[l]+opposite[l])/2;
            auto add=[&](int e,const Trace &trace,double sign)
            {
               auto shifted=flux;
               const auto base_flux=law.Flux(Narrow(anchors[e]),f.normal);
               for(int c=0;c<4;++c) shifted[c]-=base_flux[c];
               AddFaceLoad(loads[e],trace.shape,shifted,f.weight,sign);
               for(std::size_t a=0;a<trace.hats.size();++a)
                  for(std::size_t l=0;l<nent;++l)
                  {
                     long double reference=0;
                     for(int d=0;d<dim;++d) reference+=f.normal[d]*anchor_flux[e][d][l];
                     moments[e][a][l]-=dt*sign*f.weight*trace.hats[a]*(entropy[l]-reference);
                  }
            };
            add(f.left,f.minus,1);
            if(f.right>=0) add(f.right,*f.plus,-1);
            if(exterior)
            {
               for(int c=0;c<4;++c) trial.boundary[c]+=dt*f.weight*flux[c];
               for(std::size_t l=0;l<nent;++l) trial.entropy_boundary[l]+=dt*f.weight*entropy[l];
            }
         }
         raw=old;
         for(std::size_t e=0;e<cells.size();++e)
         {
            const auto increment=cells[e].Invert(loads[e]);
            for(std::size_t j=0;j<increment.size();++j) raw[e][j]+=dt*increment[j];
            CheckResidual(raw[e],increment.size());
         }
      }
      catch(const std::domain_error &) { valid=false; }
      if(!All(valid)) { trial.rejection="face_flux_or_corrector"; return trial; }

      std::vector<Wide> centre(nv);
      std::vector<std::vector<Wide>> targets;
      for(std::size_t e=0;e<cells.size();++e)
      {
         const auto &cell=cells[e];
         targets.emplace_back();
         for(int a=0;a<cell.vertices.Size();++a) targets[e].push_back(Widen(cell.Mean(raw[e],a)));
      }
      State infinity;
      infinity.fill(INFINITY);
      std::vector<State> reference(nv,infinity),high(nv),low(nv);
      std::vector<Wide> sum(nv);
      for(std::size_t e=0;e<cells.size();++e)
         for(int a=0;a<cells[e].vertices.Size();++a)
         {
            const int v=cells[e].vertices[a];
            for(unsigned c=0;c<reference[v].size();++c)
               reference[v][c]=std::min(reference[v][c],double(targets[e][a][c]));
         }
      patch_components.Reduce(reference,true);
      for(std::size_t e=0;e<cells.size();++e)
         for(int a=0;a<cells[e].vertices.Size();++a)
         {
            const int v=cells[e].vertices[a];
            for(unsigned c=0;c<sum[v].size();++c)
               sum[v][c]+=cells[e].data.hat_masses[a]*(targets[e][a][c]-reference[v][c]);
         }
      for(int v=0;v<nv;++v)
         for(unsigned c=0;c<sum[v].size();++c)
         {
            high[v][c]=double(sum[v][c]);
            low[v][c]=double(sum[v][c]-high[v][c]);
         }
      patch_components.Reduce(high,false);
      patch_components.Reduce(low,false);
      for(int v=0;v<nv;++v)
         for(unsigned c=0;c<sum[v].size();++c)
            centre[v][c]=double(reference[v][c]+((long double)high[v][c]+low[v][c])/patch_mass[v]);
      for(const auto &u:centre) valid&=law.Domain(u);
      if(!All(valid)) { trial.rejection="patch_domain"; return trial; }

      std::vector<Budget> patch_eta(nv),budget(nv);
      for(std::size_t l=0;l<nent;++l)
      {
         std::vector<long double> sum(nv,0);
         for(int a=0;a<nv;++a) patch_eta[a][l]=Eta(law,family.entropies[l],centre[a]);
         for(std::size_t e=0;e<cells.size();++e)
            for(int a=0;a<cells[e].vertices.Size();++a)
            {
               const int v=cells[e].vertices[a];
               sum[v]+=moments[e][a][l]+cells[e].data.hat_masses[a]*(anchor_eta[e][l]-patch_eta[v][l]);
            }
         ReduceWide(sum);
         long double excess=-INFINITY;
         for(int a=0;a<nv;++a)
         {
            budget[a][l]=sum[a]/patch_mass[a];
            excess=std::max(excess,-budget[a][l]);
            if(boundary_vertex[a]>0) trial.boundary_patch_excess=std::max(trial.boundary_patch_excess,-budget[a][l]);
            valid&=std::isfinite(budget[a][l])&&budget[a][l]>=-1e-11L;
         }
         MPI_Allreduce(MPI_IN_PLACE,&excess,1,MPI_LONG_DOUBLE,MPI_MAX,mesh.GetComm());
         trial.patch_excess[l]=excess;
      }
      MPI_Allreduce(MPI_IN_PLACE,&trial.boundary_patch_excess,1,MPI_LONG_DOUBLE,MPI_MAX,mesh.GetComm());
      if(!All(valid)) { trial.rejection="patch_entropy"; return trial; }

      std::vector<double> upper(nv,1);
      for(std::size_t e=0;e<cells.size();++e)
         for(int a=0;a<cells[e].vertices.Size();++a)
         {
            const int v=cells[e].vertices[a];
            const auto &r=centre[v], &z=targets[e][a];
            const double T=PhysicalEnd(law,r,z);
            const auto endpoint=Line(r,z,T);
            for(std::size_t l=0;l<nent;++l)
            {
               const long double target=moments[e][a][l]/cells[e].data.hat_masses[a]+
                                        (anchor_eta[e][l]-patch_eta[v][l]);
               const auto allowance=budget[v][l]+T*(target-budget[v][l]);
               const auto gap=(Eta(law,family.entropies[l],endpoint)-patch_eta[v][l])-allowance;
               upper[v]=std::min(upper[v],Secant(-budget[v][l],gap,T));
            }
         }
      patches.Reduce(upper,true);
      // The common coefficient, including the MPI minimum, is the one used
      // for redistribution. Check it on every member in finite precision.
      for(;;)
      {
         bool unchanged=true;
         for(std::size_t e=0;e<cells.size();++e)
            for(int a=0;a<cells[e].vertices.Size();++a)
            {
               const int v=cells[e].vertices[a];
               auto physical=[&](double t){return law.Domain(Line(centre[v],targets[e][a],t));};
               const auto t=CheckedPhysical(upper[v],physical);
               unchanged&=t==upper[v];
               upper[v]=t;
            }
         if(All(unchanged)) break;
         patches.Reduce(upper,true);
      }

      trial.state.resize(raw.size());
      for(std::size_t e=0;e<cells.size();++e)
      {
         const auto &cell=cells[e];
         Wide mean{};
         const auto raw_mean=Widen(cell.Mean(raw[e]));
         // Recombine using the actual corrected members. Normalize
         // the successive convex combinations by their accumulated mass.
         long double mass=0;
         for(int a=0;a<cell.vertices.Size();++a)
         {
            const int v=cell.vertices[a];
            const auto z=Line(centre[v],targets[e][a],upper[v]);
            const long double w=cell.data.hat_masses[a];
            mass+=w;
            mean=Line(mean,z,w/mass);
         }
         if(!law.Domain(mean)) throw std::runtime_error("corrected physical mean outside domain");
         Budget cell_budget{};
         for(std::size_t l=0;l<nent;++l)
         {
            const long double eta=Eta(law,family.entropies[l],mean);
            for(int a=0;a<cell.vertices.Size();++a)
            {
               const int v=cell.vertices[a];
               const long double original=moments[e][a][l]/cell.data.hat_masses[a]+anchor_eta[e][l]-eta;
               const long double corrected=budget[v][l]+patch_eta[v][l]-eta;
               cell_budget[l]+=cell.data.hat_masses[a]/cell.data.volume*
                  (corrected+upper[v]*(original-corrected));
            }
         }
         auto make=[&](double theta)
         {
            auto u=raw[e];
            const int n=cell.data.mass.Height();
            for(int c=0;c<4;++c)
               for(int j=0;j<n;++j) u[c*n+j]=double(mean[c]+theta*((long double)u[c*n+j]-raw_mean[c]));
            return u;
         };
         auto excess=[&](const Coefficients &u)
         {
            Budget value{};
            for(std::size_t l=0;l<nent;++l)
            {
               const auto eta=Eta(law,family.entropies[l],mean);
               for(const auto &q:cell.data.points)
                  value[l]+=q.weight/cell.data.volume*(Eta(law,family.entropies[l],EvaluateWide(u,q.shape))-eta);
               value[l]-=cell_budget[l];
            }
            return value;
         };
         double T=1;
         auto constrain=[&](const mfem::Vector &shape)
         {
            const auto raw_node=EvaluateWide(raw[e],shape);
            Wide target;
            for(int c=0;c<4;++c) target[c]=mean[c]+(raw_node[c]-raw_mean[c]);
            T=std::min(T,PhysicalEnd(law,mean,target));
         };
         for(const auto &q:cell.volume) constrain(q.shape);
         for(const auto &f:cell.own_faces) constrain(f.shape);
         for(const auto &shape:cell.plot_shapes) constrain(shape);
         if(!law.euler) cell.ScalarExtrema(raw[e],constrain);
         auto physical=[&](double t){return cell.Bounded(law,make(t));};
         T=CheckedPhysical(T,physical);
         auto endpoint=make(T);
         auto residual=excess(endpoint);
         double theta=T;
         for(std::size_t l=0;l<nent;++l)
            theta=std::min(theta,Secant(-cell_budget[l],residual[l],T));
         if(theta!=T)
         {
            theta=CheckedPhysical(theta,physical);
            endpoint=make(theta);
            residual=excess(endpoint);
         }
         trial.state[e]=std::move(endpoint);
         for(std::size_t l=0;l<nent;++l)
            trial.max_cell_excess[l]=std::max(trial.max_cell_excess[l],residual[l]);
      }
      return trial;
   }
};
}
