#pragma once
#include "pp/euler.hpp"
namespace pp
{
struct Primitive1D {double rho,u,p;};
inline State Conservative1D(const Primitive1D &v,double gamma)
{return {v.rho,v.rho*v.u,0,v.p/(gamma-1)+0.5*v.rho*v.u*v.u};}

// Exact ideal-gas Riemann reference with a positive-pressure star state.
// Root finding belongs only to the reference solution, never the DG limiter.
class RiemannReference
{
   Primitive1D left,right;
   double gamma,al,ar,ps,us;
   double Curve(double p,const Primitive1D &v,double a) const
   {
      if(p>v.p)
         return (p-v.p)*std::sqrt((2/((gamma+1)*v.rho))/(p+(gamma-1)/(gamma+1)*v.p));
      return 2*a/(gamma-1)*(std::pow(p/v.p,(gamma-1)/(2*gamma))-1);
   }
   Primitive1D Star(const Primitive1D &v) const
   {
      const double r=ps/v.p,b=(gamma-1)/(gamma+1);
      return {ps>v.p?v.rho*(r+b)/(b*r+1):v.rho*std::pow(r,1/gamma),us,ps};
   }
public:
   RiemannReference(Primitive1D l,Primitive1D r,double g):left(l),right(r),gamma(g)
   {
      if(!std::isfinite(g)||g<=1) throw std::invalid_argument("invalid reference gamma");
      for(const auto &v:{l,r})
         if(!(v.rho>0&&v.p>0)||!std::isfinite(v.rho)||!std::isfinite(v.p)||!std::isfinite(v.u))
            throw std::invalid_argument("invalid Riemann reference state");
      al=std::sqrt(g*l.p/l.rho);ar=std::sqrt(g*r.p/r.rho);
      if(r.u-l.u>=2*(al+ar)/(g-1))
         throw std::invalid_argument("vacuum requires the separate vacuum reference");
      auto f=[&](double p){return Curve(p,l,al)+Curve(p,r,ar)+r.u-l.u;};
      double lo=0,hi=std::max(l.p,r.p);
      while(f(hi)<0)
      {hi*=2;if(!std::isfinite(hi)) throw std::runtime_error("reference pressure bracket overflow");}
      for(int i=0;i<160;++i)
      {
         const double mid=lo+0.5*(hi-lo);
         if(mid==lo||mid==hi) break;
         if(f(mid)<0) lo=mid;else hi=mid;
      }
      ps=lo+0.5*(hi-lo);
      us=0.5*(l.u+r.u+Curve(ps,r,ar)-Curve(ps,l,al));
      if(!(ps>0)||!std::isfinite(ps)||!std::isfinite(us)) throw std::runtime_error("invalid star reference state");
   }
   double Pressure() const {return ps;}
   double Velocity() const {return us;}
   double PressureResidual() const {return Curve(ps,left,al)+Curve(ps,right,ar)+right.u-left.u;}
   Primitive1D Sample(double x,double time) const
   {
      if(!std::isfinite(x)||!std::isfinite(time)||time<0) throw std::invalid_argument("invalid reference sample");
      if(time==0) return x<0?left:right;
      const double xi=x/time;
      if(xi<=us)
      {
         if(ps>left.p)
         {
            const double speed=left.u-al*std::sqrt((gamma+1)/(2*gamma)*ps/left.p+(gamma-1)/(2*gamma));
            return xi<=speed?left:Star(left);
         }
         const double astar=al*std::pow(ps/left.p,(gamma-1)/(2*gamma));
         if(xi<=left.u-al) return left;
         if(xi>=us-astar) return Star(left);
         const double u=2/(gamma+1)*(al+(gamma-1)*left.u/2+xi);
         const double a=2/(gamma+1)*(al+(gamma-1)*(left.u-xi)/2),r=a/al;
         return {left.rho*std::pow(r,2/(gamma-1)),u,left.p*std::pow(r,2*gamma/(gamma-1))};
      }
      if(ps>right.p)
      {
         const double speed=right.u+ar*std::sqrt((gamma+1)/(2*gamma)*ps/right.p+(gamma-1)/(2*gamma));
         return xi>=speed?right:Star(right);
      }
      const double astar=ar*std::pow(ps/right.p,(gamma-1)/(2*gamma));
      if(xi>=right.u+ar) return right;
      if(xi<=us+astar) return Star(right);
      const double u=2/(gamma+1)*(-ar+(gamma-1)*right.u/2+xi);
      const double a=2/(gamma+1)*(ar+(gamma-1)*(xi-right.u)/2),r=a/ar;
      return {right.rho*std::pow(r,2/(gamma-1)),u,right.p*std::pow(r,2*gamma/(gamma-1))};
   }
};
}
