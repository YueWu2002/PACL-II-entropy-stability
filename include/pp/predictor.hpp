#pragma once
#include "mfem.hpp"
#include <functional>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace pp
{
using Coefficients=std::vector<double>;
using ValidatePredictor=std::function<void(const Coefficients &)>;
using LocalResidual=std::function<Coefficients(const Coefficients &)>;
struct Prediction
{
   std::vector<Coefficients> states;
   std::vector<double> times,weights;
   int picard_updates=0;
};
inline void CheckResidual(const Coefficients &v,std::size_t size)
{
   if(v.size()!=size) throw std::invalid_argument("local residual size mismatch");
   for(double x:v) if(!std::isfinite(x)) throw std::domain_error("nonfinite predictor residual");
}
inline Prediction CRK3(const Coefficients &old,double dt,const LocalResidual &local,const ValidatePredictor &validate={})
{
   Prediction out;
   out.times={0,1.0/3,2.0/3}; out.weights={0.25,0,0.75};
   out.states={old,old,old};
   if(validate) validate(old);
   auto first=local(old); CheckResidual(first,old.size());
   for(std::size_t j=0;j<old.size();++j) out.states[1][j]+=dt*first[j]/3;
   if(validate) validate(out.states[1]);
   auto second=local(out.states[1]); CheckResidual(second,old.size());
   for(std::size_t j=0;j<old.size();++j) out.states[2][j]+=2*dt*second[j]/3;
   if(validate) validate(out.states[2]);
   return out;
}
class ADERTime
{
   int n,updates;
   std::vector<double> nodes,weights;
   mfem::DenseMatrix kernel;
   double Basis(int i,double x) const
   {
      double v=1;
      for(int j=0;j<n;++j) if(i!=j) v*=(x-nodes[j])/(nodes[i]-nodes[j]);
      return v;
   }
   double Derivative(int i,double x) const
   {
      double sum=0;
      for(int k=0;k<n;++k) if(k!=i)
      {
         double v=1/(nodes[i]-nodes[k]);
         for(int j=0;j<n;++j) if(j!=i&&j!=k) v*=(x-nodes[j])/(nodes[i]-nodes[j]);
         sum+=v;
      }
      return sum;
   }
public:
   explicit ADERTime(int p,const mfem::IntegrationRule *custom=nullptr,int iterations=0):
      n(p+1),updates(iterations?iterations:n),kernel(n)
   {
      if(p<1) throw std::invalid_argument("ADER space degree must be positive");
      mfem::IntegrationRule rule;
      if(!custom) mfem::QuadratureFunctions1D::GaussLegendre(n,&rule);
      const auto &integration=custom?*custom:rule;
      if(integration.GetNPoints()!=n) throw std::invalid_argument("predictor rule size");
      for(int i=0;i<n;++i)
      { nodes.push_back(integration.IntPoint(i).x); weights.push_back(integration.IntPoint(i).weight); }
      mfem::DenseMatrix temporal(n);
      // Row i is the test function; column j is the unknown time value.
      for(int i=0;i<n;++i)
         for(int j=0;j<n;++j)
            temporal(i,j)=Basis(i,1)*Basis(j,1)-weights[j]*Derivative(i,nodes[j]);
      mfem::DenseMatrixInverse inverse(temporal);
      inverse.GetInverseMatrix(kernel);
      for(int i=0;i<n;++i)
         for(int j=0;j<n;++j) kernel(i,j)*=weights[j];
   }
   double OperatorNorm() const
   {
      double norm=0;
      for(int i=0;i<n;++i)
      {
         double row=0;
         for(int j=0;j<n;++j) row+=std::abs(kernel(i,j));
         norm=std::max(norm,row);
      }
      return norm;
   }
   Prediction Predict(const Coefficients &old,double dt,const LocalResidual &local,const ValidatePredictor &validate={}) const
   {
      Prediction out;
      if(validate) validate(old);
      out.times=nodes; out.weights=weights; out.states.assign(n,old);
      // Jacobi/Picard: every RHS uses the preceding complete iteration.
      for(int iteration=0;iteration<updates;++iteration)
      {
         std::vector<Coefficients> rhs;
         // The initial time polynomial is constant and LocalResidual is autonomous.
         const int count=iteration==0?1:n;
         for(int j=0;j<count;++j)
         { rhs.push_back(local(out.states[j])); CheckResidual(rhs.back(),old.size()); }
         auto next=std::vector<Coefficients>(n,old);
         for(int i=0;i<n;++i)
            for(int j=0;j<n;++j)
               for(std::size_t d=0;d<old.size();++d) next[i][d]+=dt*kernel(i,j)*rhs[iteration==0?0:j][d];
         if(validate) for(const auto &state:next) validate(state);
         out.states=std::move(next); ++out.picard_updates;
      }
      return out;
   }
};
}
