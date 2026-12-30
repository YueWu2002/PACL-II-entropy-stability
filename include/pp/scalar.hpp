#pragma once
#include "pp/euler.hpp"
#include <functional>
#include <vector>
#include <limits>
namespace pp
{
// Machine-precision repair of scalar raw hat averages only. The prescribed
// bounds are unchanged; larger violations still require a time-step retry.
inline double ScalarHatTolerance(double upper)
{
   const double epsilon=std::numeric_limits<double>::epsilon();
   return std::max(upper*epsilon,epsilon);
}
inline bool AdmitScalarHat(double &value,double lower,double upper)
{
   if(!std::isfinite(value)) return false;
   const double tolerance=ScalarHatTolerance(upper);
   if(value<lower)
   {
      if(lower-value>tolerance) return false;
      value=lower;
   }
   else if(value>upper)
   {
      if(value-upper>tolerance) return false;
      value=upper;
   }
   return true;
}
struct ScalarLaw
{
   std::function<double(double,const Normal &)> normal_flux;
   // Bounds over the entire closed state interval, not just endpoints for
   // nonconvex laws. Evaluate bounds from the current corrector traces.
   std::function<WaveBounds(double,double,const Normal &)> speed_bounds;
};
inline ScalarLaw LinearAdvection(Normal velocity)
{
   return {[velocity](double u,const Normal &n){return u*(velocity[0]*n[0]+velocity[1]*n[1]);},
      [velocity](double,double,const Normal &n){double a=velocity[0]*n[0]+velocity[1]*n[1];return WaveBounds{std::min(0.0,a),std::max(0.0,a)};}};
}
// Flux components coefficient[d]*u^2/2; supports both conventions in papers.
inline ScalarLaw Burgers(Normal coefficient)
{
   return {[coefficient](double u,const Normal &n){return 0.5*u*u*(coefficient[0]*n[0]+coefficient[1]*n[1]);},
      [coefficient](double l,double r,const Normal &n){double a=coefficient[0]*n[0]+coefficient[1]*n[1];return WaveBounds{std::min({0.0,a*l,a*r}),std::max({0.0,a*l,a*r})};}};
}
// Nonconvex Buckley--Leverett flux, optionally directed in the plane.
inline double BuckleyFlux(double u)
{
   if(!std::isfinite(u)) throw std::domain_error("nonfinite Buckley state");
   const double scale=std::max(1.0,std::abs(u)),a=u/scale,b=(1-u)/scale;
   return 4*a*a/(4*a*a+b*b);
}
inline double BuckleyDerivative(double u)
{
   if(!std::isfinite(u)) throw std::domain_error("nonfinite Buckley state");
   const double scale=std::max(1.0,std::abs(u)),a=u/scale,b=(1-u)/scale;
   const double denominator=4*a*a+b*b;
   return (8*a*b/(denominator*denominator))/scale/scale;
}
inline ScalarLaw BuckleyLeverett(Normal direction={1,0})
{
   return {[direction](double u,const Normal &n)
      {return BuckleyFlux(u)*(direction[0]*n[0]+direction[1]*n[1]);},
      [direction](double left,double right,const Normal &n)
      {
         if(!std::isfinite(left)||!std::isfinite(right)) throw std::domain_error("nonfinite Buckley interval");
         const double a=direction[0]*n[0]+direction[1]*n[1];
         const double lo=std::min(left,right),hi=std::max(left,right);
         WaveBounds result{0,0};
         auto include=[&](double u)
         {
            double speed=a*BuckleyDerivative(u);
            result.left=std::min(result.left,speed);result.right=std::max(result.right,speed);
         };
         include(lo);include(hi);
         // f''=0 iff 10u^3-15u^2+1=0. All three real roots matter
         // when finite predictor traces extend outside the invariant interval.
         static const std::array<double,3> critical=[]
         {
            std::array<double,3> roots{};
            for(int k=0;k<3;++k) roots[k]=0.5+std::cos((std::acos(0.6)+2*k*std::acos(-1.0))/3);
            return roots;
         }();
         for(double u:critical) if(lo<=u&&u<=hi) include(u);
         return result;
      }};
}
inline double ScalarHLL(const ScalarLaw &law,double left,double right,const Normal &n,WaveBounds speeds)
{
   if(!std::isfinite(left)||!std::isfinite(right)) throw std::domain_error("nonfinite scalar trace");
   double fl=law.normal_flux(left,n),fr=law.normal_flux(right,n);
   double result;
   if(speeds.left==0&&speeds.right==0) result=0.5*(fl+fr);
   else if(speeds.left>=0) result=fl;
   else if(speeds.right<=0) result=fr;
   else result=(speeds.right*fl-speeds.left*fr+speeds.left*speeds.right*(right-left))/(speeds.right-speeds.left);
   if(!std::isfinite(result)) throw std::domain_error("nonfinite scalar HLL flux");
   return result;
}
inline double ScalarScaling(double centre,double target,double lower,double upper)
{
   if(!std::isfinite(centre)||!std::isfinite(target)||!(lower<=centre&&centre<=upper))
      throw std::domain_error("inadmissible scalar centre or target");
   if(target>upper) return (upper-centre)/(target-centre);
   if(target<lower) return (centre-lower)/(centre-target);
   return 1;
}
struct ScalarMember
{
   double mass,weighted_mean;
   std::vector<double> volume_values;
};
struct ScalarPatchResult
{
   double centre=0,theta=1;
   std::vector<double> corrected_means;
};
inline ScalarPatchResult LimitScalarPatch(const std::vector<ScalarMember> &members,
                                          bool method1,double lower,double upper)
{
   if(members.empty()||!std::isfinite(lower)||!std::isfinite(upper)||lower>upper)
      throw std::invalid_argument("invalid scalar patch");
   ScalarPatchResult out;double mass=0;
   for(const auto &m:members)
   {
      if(!(m.mass>0)||!std::isfinite(m.mass)||!std::isfinite(m.weighted_mean)) throw std::domain_error("invalid scalar moment");
      mass+=m.mass;out.centre+=m.mass*m.weighted_mean;
   }
   out.centre/=mass;
   if(!AdmitScalarHat(out.centre,lower,upper))
      throw std::domain_error("inadmissible raw scalar hat average");
   for(const auto &m:members)
   {
      if(method1)
      {
         if(m.volume_values.empty()) throw std::invalid_argument("missing scalar samples");
         for(double v:m.volume_values) out.theta=std::min(out.theta,ScalarScaling(out.centre,v,lower,upper));
      }
      else out.theta=std::min(out.theta,ScalarScaling(out.centre,m.weighted_mean,lower,upper));
   }
   for(const auto &m:members) out.corrected_means.push_back((1-out.theta)*out.centre+out.theta*m.weighted_mean);
   return out;
}
}
