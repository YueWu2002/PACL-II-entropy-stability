#pragma once
#include "pp/face_exchange.hpp"
#include "pp/stepper.hpp"

namespace pp::output
{
// Output-only LDG trace: reversing the face orientation and swapping states
// leaves this scalar unchanged. Raw density is never clipped here.
inline double DensityTrace(const State &left,const State &right,const Normal &normal,double gamma)
{
   const auto speed=Einfeldt(left,right,normal,gamma);
   if(speed.left==0&&speed.right==0) return 0.5*left[0]+0.5*right[0];
   const double value=(speed.right*left[0]-speed.left*right[0])/(speed.right-speed.left);
   if(!std::isfinite(value)) throw std::domain_error("nonfinite LDG density trace");
   return value;
}

// Component-major coefficients of the physical weak gradient, in the original
// DG space. Uses the solver's quadrature and neighbour exchange, but no solver
// residual, time-step or limiter is modified.
inline std::vector<Coefficients> DensityGradient(mfem::ParMesh &mesh,
   mfem::ParFiniteElementSpace &space,const std::vector<Coefficients> &state,
   double time,double gamma,const BoundaryState &boundary)
{
   const int dim=mesh.Dimension();
   EulerFaceExchange exchange(mesh,*space.FEColl());
   exchange.Update(state);
   std::vector<Coefficients> load(mesh.GetNE());
   std::vector<std::unique_ptr<CellData>> cells;
   for(int e=0;e<mesh.GetNE();++e)
   {
      const auto &fe=*space.GetFE(e);const int nd=fe.GetDof();
      cells.push_back(std::make_unique<CellData>(fe,*mesh.GetElementTransformation(e),fe.GetOrder()));
      load[e].assign(dim*nd,0);
      for(const auto &point:cells.back()->points)
      {
         double rho=0;for(int i=0;i<nd;++i) rho+=state[e][i]*point.shape[i];
         for(int d=0;d<dim;++d) for(int i=0;i<nd;++i)
            load[e][d*nd+i]-=point.weight*rho*point.gradient(i,d);
      }
   }
   auto add_face=[&](mfem::FaceElementTransformations &tr,bool shared)
   {
      const int left=tr.Elem1No,right=tr.Elem2No;
      const auto &fe=*space.GetFE(left);
      mfem::IntegrationRule rule;
      if(dim==1) {rule.SetSize(1);rule.IntPoint(0).Set1(0.0);rule.IntPoint(0).weight=1;}
      else mfem::QuadratureFunctions1D::GaussLegendre(fe.GetOrder()+1,&rule);
      for(int q=0;q<rule.GetNPoints();++q)
      {
         const auto &ip=rule.IntPoint(q);tr.SetAllIntPoints(&ip);
         Normal normal{};double weight=1;
         if(dim==1) normal[0]=tr.GetElement1IntPoint().x<0.5?-1:1;
         else
         {
            mfem::Vector n(dim);mfem::CalcOrtho(tr.Jacobian(),n);
            const double length=n.Norml2();weight=ip.weight*length;
            for(int d=0;d<dim;++d) normal[d]=n[d]/length;
         }
         mfem::Vector ls(fe.GetDof()),rs,x(dim);
         fe.CalcShape(tr.GetElement1IntPoint(),ls);tr.Transform(ip,x);
         const State ul=Evaluate(state[left],ls);
         State ur;
         if(shared) ur=exchange.Neighbour(right-mesh.GetNE(),tr.GetElement2IntPoint());
         else if(right>=0)
         {
            rs.SetSize(space.GetFE(right)->GetDof());
            space.GetFE(right)->CalcShape(tr.GetElement2IntPoint(),rs);
            ur=Evaluate(state[right],rs);
         }
         else ur=boundary(ul,x,normal,time);
         const double rho=DensityTrace(ul,ur,normal,gamma);
         for(int d=0;d<dim;++d)
         {
            for(int i=0;i<ls.Size();++i) load[left][d*ls.Size()+i]+=weight*rho*normal[d]*ls[i];
            if(!shared&&right>=0) for(int i=0;i<rs.Size();++i)
               load[right][d*rs.Size()+i]-=weight*rho*normal[d]*rs[i];
         }
      }
   };
   mesh.ExchangeFaceNbrData();
   for(int f=0;f<mesh.GetNumFaces();++f)
   {
      if(mesh.GetFaceInformation(f).IsShared()) continue;
      auto *tr=mesh.GetFaceElementTransformations(f);if(tr) add_face(*tr,false);
   }
   for(int f=0;f<mesh.GetNSharedFaces();++f) add_face(*mesh.GetSharedFaceTransformations(f),true);
   for(int e=0;e<mesh.GetNE();++e)
   {
      const int nd=space.GetFE(e)->GetDof();
      mfem::DenseMatrixInverse inverse(cells[e]->mass);
      mfem::Vector rhs(nd),answer(nd);
      for(int d=0;d<dim;++d)
      {
         for(int i=0;i<nd;++i) rhs[i]=load[e][d*nd+i];
         inverse.Mult(rhs,answer);
         for(int i=0;i<nd;++i)
         {
            if(!std::isfinite(answer[i])) throw std::domain_error("nonfinite LDG density gradient");
            load[e][d*nd+i]=answer[i];
         }
      }
   }
   return load;
}
}
