#pragma once
#include "pp/mesh_limiter.hpp"
#include <sstream>
#include <iomanip>

namespace pp
{
using BoundaryState=std::function<State(const State &,const mfem::Vector &,const Normal &,double)>;
struct SharedPoint
{
   int left,right;
   double weight;
   Normal normal;
   mfem::Vector location,left_shape,right_shape;
};
struct StepResult
{
   std::vector<Coefficients> state;
   double dt=0;
   int rejections=0;
   LimiterStats limiter;
   std::vector<std::string> reasons;
};
class SerialEulerStepper
{
   std::vector<std::unique_ptr<CellData>> cells;
   std::vector<std::unique_ptr<EulerCellOperator>> operators;
   std::vector<SharedPoint> faces;
   SerialEulerLimiter limiter;
   ADERTime ader;
   double gamma;
   int ader_node_count;
public:
   SerialEulerStepper(mfem::Mesh &mesh,mfem::FiniteElementSpace &space,int p,double gas_gamma,double epsilon=1e-13)
      :limiter(mesh,space,p,epsilon,gas_gamma),ader(p),gamma(gas_gamma),ader_node_count(p+1)
   {
      for(int e=0;e<mesh.GetNE();++e)
      {
         const auto &fe=*space.GetFE(e);auto &map=*mesh.GetElementTransformation(e);
         cells.push_back(std::make_unique<CellData>(fe,map,p));
         operators.push_back(std::make_unique<EulerCellOperator>(*cells.back(),CellBoundary(fe,map,p),gamma));
      }
      mfem::IntegrationRule line;mfem::QuadratureFunctions1D::GaussLegendre(p+1,&line);
      for(int f=0;f<mesh.GetNumFaces();++f)
      {
         auto *tr=mesh.GetFaceElementTransformations(f);
         if(!tr) throw std::runtime_error("missing face transformation");
         for(int q=0;q<line.GetNPoints();++q)
         {
            const auto &ip=line.IntPoint(q);tr->SetAllIntPoints(&ip);
            SharedPoint node;node.left=tr->Elem1No;node.right=tr->Elem2No;
            mfem::Vector normal(2);mfem::CalcOrtho(tr->Jacobian(),normal);
            double length=normal.Norml2();node.weight=ip.weight*length;
            node.normal={normal[0]/length,normal[1]/length};
            node.location.SetSize(2);tr->Transform(ip,node.location);
            const auto &left=*space.GetFE(node.left);
            node.left_shape.SetSize(left.GetDof());left.CalcShape(tr->GetElement1IntPoint(),node.left_shape);
            if(node.right>=0)
            {
               const auto &right=*space.GetFE(node.right);
               node.right_shape.SetSize(right.GetDof());right.CalcShape(tr->GetElement2IntPoint(),node.right_shape);
            }
            faces.push_back(std::move(node));
         }
      }
   }
   StepResult Advance(const std::vector<Coefficients> &old,double time,double requested_dt,
                      bool use_ader,PatchMethod method,const BoundaryState &boundary) const
   {
      if(old.size()!=cells.size()||!(requested_dt>0)||!std::isfinite(requested_dt))
         throw std::invalid_argument("invalid time step input");
      StepResult out;out.dt=requested_dt;
      for(int attempt=0;attempt<=5;++attempt)
      {
         if(time+out.dt==time) throw std::runtime_error("time step cannot advance floating point time");
         try
         {
            std::vector<Prediction> predictions;
            std::vector<Coefficients> loads;
            for(std::size_t e=0;e<old.size();++e)
            {
               auto local=[&,e](const Coefficients &u){return operators[e]->Local(u);};
               int validation_index=0;
               auto validate=[&,e](const Coefficients &u)
               {
                  const int index=validation_index++;
                  try { operators[e]->ValidateDensity(u); }
                  catch(const std::domain_error &error)
                  {
                     const std::string stage=use_ader?
                        (index==0?"old":("Picard="+std::to_string((index-1)/(ader_node_count)+1)+
                         ", time_node="+std::to_string((index-1)%ader_node_count))):
                        ("cRK_stage="+std::to_string(index+1));
                     throw std::domain_error("cell="+std::to_string(e)+", "+stage+", "+error.what());
                  }
               };
               predictions.push_back(use_ader?ader.Predict(old[e],out.dt,local,validate):CRK3(old[e],out.dt,local,validate));
               loads.emplace_back(old[e].size(),0);
               const auto &prediction=predictions.back();
               for(std::size_t j=0;j<prediction.states.size();++j)
               {
                  auto volume=operators[e]->Volume(prediction.states[j]);
                  for(std::size_t d=0;d<volume.size();++d) loads[e][d]+=prediction.weights[j]*volume[d];
               }
            }
            for(std::size_t a=0;a<faces.size();++a)
            {
               const auto &f=faces[a];const auto &prediction=predictions[f.left];
               for(std::size_t j=0;j<prediction.states.size();++j)
               {
                  auto left=Evaluate(prediction.states[j],f.left_shape);
                  auto right=f.right>=0?Evaluate(predictions[f.right].states[j],f.right_shape):
                     boundary(left,f.location,f.normal,time+out.dt*prediction.times[j]);
                  auto flux=FrozenHLL(left,right,f.normal,gamma,Einfeldt(left,right,f.normal,gamma));
                  AddFaceLoad(loads[f.left],f.left_shape,flux,f.weight*prediction.weights[j],1);
                  if(f.right>=0) AddFaceLoad(loads[f.right],f.right_shape,flux,f.weight*prediction.weights[j],-1);
               }
            }
            auto raw=old;
            for(std::size_t e=0;e<raw.size();++e)
            {
               auto increment=operators[e]->ApplyInverseMass(loads[e]);
               for(std::size_t j=0;j<raw[e].size();++j) raw[e][j]+=out.dt*increment[j];
            }
            out.state=limiter.Apply(raw,method,out.limiter);
            return out;
         }
         catch(const std::domain_error &error)
         {
            out.reasons.push_back(error.what());++out.rejections;
            if(attempt==5)
            {
               std::ostringstream message;
               message << std::setprecision(17)
                       << "restart limit exceeded: maximum=5, completed_restarts=5"
                       << ", failed_attempts=" << out.rejections
                       << ", time=" << time << ", requested_dt=" << requested_dt
                       << ", failed_dt=" << out.dt << ", reasons=";
               for(std::size_t i=0;i<out.reasons.size();++i)
                  message << (i ? "; " : "") << out.reasons[i];
               throw std::runtime_error(message.str());
            }
            out.dt*=0.5;
         }
      }
      throw std::logic_error("unreachable step loop");
   }
};
}
