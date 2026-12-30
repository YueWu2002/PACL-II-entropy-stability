#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pp
{
// Uniform 2D conservative layout; 1D problems use zero transverse momentum.
using State = std::array<double,4>;
using Normal = std::array<double,2>;
inline bool Finite(const State &u)
{
   for (double v:u) { if (!std::isfinite(v)) { return false; } }
   return true;
}
inline double InternalEnergy(const State &u)
{
   if (!(u[0]>0) || !Finite(u)) { return -INFINITY; }
   return u[3] - 0.5*(u[1]*(u[1]/u[0])+u[2]*(u[2]/u[0]));
}
inline bool Admissible(const State &u)
{ return Finite(u) && u[0]>0 && InternalEnergy(u)>0; }
inline State Blend(const State &m, const State &v, double t)
{
   State u{};
   for (int j=0;j<4;++j) { u[j]=(1-t)*m[j]+t*v[j]; }
   return u;
}
inline State EulerFlux(const State &u, const Normal &n, double gamma)
{
   if (!Finite(u) || !(u[0]>0) || !(gamma>1))
   { throw std::domain_error("undefined Euler physical flux"); }
   const double vn=(u[1]*n[0]+u[2]*n[1])/u[0];
   const double pressure=(gamma-1)*InternalEnergy(u);
   State f={u[0]*vn,u[1]*vn+pressure*n[0],u[2]*vn+pressure*n[1],(u[3]+pressure)*vn};
   if (!Finite(f)) { throw std::domain_error("nonfinite Euler flux"); }
   return f;
}
struct WaveBounds { double left, right; };
// Bounds include both physical acoustic fans and the Roe acoustic fan.
// n is a unit normal; geometric face measure is applied by the caller.
inline WaveBounds Einfeldt(const State &l,const State &r,const Normal &n,double gamma)
{
   if (!Finite(l)||!Finite(r)||!(l[0]>0)||!(r[0]>0)||!(gamma>1))
   { throw std::domain_error("Einfeldt needs finite positive-density traces"); }
   const double pl=(gamma-1)*InternalEnergy(l),pr=(gamma-1)*InternalEnergy(r);
   if(!std::isfinite(pl)||!std::isfinite(pr))
      throw std::domain_error("nonfinite pressure in Einfeldt estimate");
   const double cl2=gamma*std::max(pl,0.0)/l[0],cr2=gamma*std::max(pr,0.0)/r[0];
   const double cl=std::sqrt(cl2),cr=std::sqrt(cr2);
   const double vl=(l[1]*n[0]+l[2]*n[1])/l[0],vr=(r[1]*n[0]+r[2]*n[1])/r[0];
   const double sl=std::sqrt(l[0]),sr=std::sqrt(r[0]);
   const double wl=sl/(sl+sr),wr=sr/(sl+sr);
   const double ux=wl*l[1]/l[0]+wr*r[1]/r[0];
   const double uy=wl*l[2]/l[0]+wr*r[2]/r[0];
   const double dx=l[1]/l[0]-r[1]/r[0],dy=l[2]/l[0]-r[2]/r[0];
   const double c2=wl*cl2+wr*cr2+0.5*(gamma-1)*wl*wr*(dx*dx+dy*dy);
   if (!(c2>=0)||!std::isfinite(c2)||!std::isfinite(vl)||!std::isfinite(vr))
      throw std::domain_error("invalid Einfeldt speed");
   const double v=ux*n[0]+uy*n[1],c=std::sqrt(c2);
   return {std::min({0.0,vl-cl,vr-cr,v-c}),std::max({0.0,vl+cl,vr+cr,v+c})};
}
inline State FrozenHLL(const State &l,const State &r,const Normal &n,double gamma,WaveBounds s)
{
   const State fl=EulerFlux(l,n,gamma),fr=EulerFlux(r,n,gamma);
   if (!std::isfinite(s.left)||!std::isfinite(s.right))
   { throw std::domain_error("nonfinite HLL speeds"); }
   if(s.left==0 && s.right==0)
   {
      State average{};
      for(int j=0;j<4;++j) average[j]=0.5*fl[j]+0.5*fr[j];
      return average;
   }
   if (s.left>=0) { return fl; }
   if (s.right<=0) { return fr; }
   State f{};
   for (int j=0;j<4;++j)
   { f[j]=(s.right*fl[j]-s.left*fr[j]+s.left*s.right*(r[j]-l[j]))/(s.right-s.left); }
   if (!Finite(f)) { throw std::domain_error("nonfinite HLL flux"); }
   return f;
}
// Explicit Zhang--Shu convex scaling: density bound followed by the
// concavity bound for internal energy. This is sufficient, not maximal.
inline double EulerScaling(const State &m,const State &v,double epsilon=1e-13,double gamma=1.4)
{
   if (!Admissible(m)||!Finite(v)||!(epsilon>0)||!std::isfinite(epsilon)||!(gamma>1))
   { throw std::domain_error("invalid limiter centre or target"); }
   const double rho_floor=epsilon,qm=InternalEnergy(m);
   const double q_floor=epsilon/(gamma-1);
   if(m[0]<rho_floor||qm<q_floor)
      throw std::domain_error("reject step: limiter centre below absolute threshold");
   double theta=1;
   // A small inward rounding margin is applied only to active coefficients.
   constexpr double inward=1-32*2.2204460492503131e-16;
   if (v[0]<rho_floor)
   { theta=inward*(m[0]-rho_floor)/(m[0]-v[0]); }
   const State density_limited=Blend(m,v,theta);
   const double q=InternalEnergy(density_limited);
   if (!std::isfinite(q)) { throw std::domain_error("nonfinite scaling state"); }
   if (q<q_floor)
   { theta*=inward*(qm-q_floor)/(qm-q); }
   return std::clamp(theta,0.0,1.0);
}
}
