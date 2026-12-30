#pragma once
#include "pp/scalar.hpp"
#include "pp/spatial.hpp"

namespace pp::pacl
{
enum class Entropy { Square, Exponential, Phi, ShiftedPhi, Physical, Harten };
enum class Method { SSP, ADER, LW };
constexpr double floor=1e-13;
using Wide=std::array<long double,4>;

inline long double Pressure(const Wide &u,double gamma)
{
   return (gamma-1)*(u[3]-(u[1]*u[1]+u[2]*u[2])/(2*u[0]));
}
template <typename T> Wide Widen(const std::array<T,4> &u)
{ return {u[0],u[1],u[2],u[3]}; }

struct Physics
{
   bool euler,buckley;
   double lower,upper,gamma;
   ScalarLaw scalar;
   Physics(bool gas,bool bl,double lo,double hi,double g)
      :euler(gas),buckley(bl),lower(lo),upper(hi),gamma(g),
       scalar(bl?BuckleyLeverett():LinearAdvection({1,0})) {}

   bool Domain(const Wide &u) const
   {
      for(auto value:u) if(!std::isfinite(value)) return false;
      return euler?u[0]>=floor&&Pressure(u,gamma)>=floor:u[0]>=lower&&u[0]<=upper;
   }
   State Flux(const State &u,const Normal &n) const
   {
      if(euler) return EulerFlux(u,n,gamma);
      return {scalar.normal_flux(u[0],n),0,0,0};
   }
   State HLL(const State &left,const State &right,const Normal &n) const
   {
      if(euler) return FrozenHLL(left,right,n,gamma,Einfeldt(left,right,n,gamma));
      return {ScalarHLL(scalar,left[0],right[0],n,scalar.speed_bounds(left[0],right[0],n)),0,0,0};
   }
   double Speed(const State &u) const
   {
      return euler?std::hypot(u[1],u[2])/u[0]+std::sqrt(gamma*Pressure(Widen(u),gamma)/u[0]):
         buckley?std::abs(BuckleyDerivative(u[0])):1;
   }
   Wide Project(Wide u) const
   {
      for(auto value:u) if(!std::isfinite(value)) throw std::domain_error("nonfinite CK diagnostic");
      if(Domain(u)) return u;
      if(!euler) { u[0]=std::clamp(u[0],(long double)lower,(long double)upper); return u; }
      // Translate the minimum internal energy, then project onto the
      // rotated Lorentz cone intersected with rho >= floor.
      const long double energy_floor=(long double)floor/(gamma-1);
      const long double e=u[3]-energy_floor, root2=std::sqrt(2.L);
      const long double t=(u[0]+e)/root2,x=(u[0]-e)/root2;
      const long double norm=std::hypot(x,std::hypot(u[1],u[2]));
      const long double tp=std::max(0.L,(t+norm)/2);
      const long double factor=norm>0?std::min(1.L,tp/norm):0;
      const long double rho=(tp+factor*x)/root2;
      if(t>=norm&&u[0]>=floor) return u;
      if(t<norm&&rho>=floor)
      {
         u={rho,factor*u[1],factor*u[2],energy_floor+(tp-factor*x)/root2};
      }
      else
      {
         const long double m2=u[1]*u[1]+u[2]*u[2];
         auto gap=[&](long double lambda)
         {
            const auto scale=1+lambda/floor;
            return e+lambda-m2/(2*floor*scale*scale);
         };
         long double lo=0,hi=std::max(1.L,std::abs(e)+std::sqrt(m2));
         while(gap(hi)<0) hi*=2;
         if(gap(0)<0)
            for(int i=0;i<180;++i)
            {
               const auto mid=(lo+hi)/2;
               if(gap(mid)<0) lo=mid; else hi=mid;
            }
         else hi=0;
         const auto scale=1+hi/floor;
         u={floor,u[1]/scale,u[2]/scale,energy_floor+e+hi};
      }
      const auto minimum=energy_floor+(u[1]*u[1]+u[2]*u[2])/(2*u[0]);
      u[3]=std::max(u[3],minimum);
      while(!Domain(u)) u[3]=std::nextafter(u[3],std::numeric_limits<long double>::infinity());
      return u;
   }
};

inline long double Eta(const Physics &law,Entropy entropy,const Wide &u)
{
   if(!law.Domain(u)) throw std::domain_error("entropy state outside domain");
   switch(entropy)
   {
      case Entropy::Square: return u[0]*u[0]/2;
      case Entropy::Exponential: return std::exp(u[0]);
      case Entropy::Phi:
      case Entropy::ShiftedPhi:
      {
         const auto z=u[0]-(entropy==Entropy::ShiftedPhi?1:0);
         return z*std::atan(20*z)-std::log1p(400*z*z)/40;
      }
      case Entropy::Physical:
      case Entropy::Harten:
      {
         const auto s=std::log(Pressure(u,law.gamma))-law.gamma*std::log(u[0]);
         return entropy==Entropy::Physical?-u[0]*s/(law.gamma-1):u[0]*std::expm1(-s/law.gamma);
      }
   }
   throw std::logic_error("unknown entropy");
}
inline Wide EtaGradient(const Physics &law,Entropy entropy,const Wide &u)
{
   if(!law.Domain(u)) throw std::domain_error("entropy anchor outside domain");
   switch(entropy)
   {
      case Entropy::Square: return {u[0],0,0,0};
      case Entropy::Exponential: return {std::exp(u[0]),0,0,0};
      case Entropy::Phi: return {std::atan(20*u[0]),0,0,0};
      case Entropy::ShiftedPhi: return {std::atan(20*(u[0]-1)),0,0,0};
      default: break;
   }
   const auto p=Pressure(u,law.gamma), g=static_cast<long double>(law.gamma);
   const auto vx=u[1]/u[0], vy=u[2]/u[0];
   const auto s=std::log(p)-g*std::log(u[0]);
   const auto ep=std::exp(-s/g);
   const auto factor=entropy==Entropy::Physical?-u[0]/(g-1):-u[0]*ep/g;
   const auto dp=factor*(g-1)/p;
   return {Eta(law,entropy,u)/u[0]-factor*g/u[0]+dp*(vx*vx+vy*vy)/2,
           -dp*vx,-dp*vy,dp};
}

inline long double EntropyFlux(const Physics &law,Entropy entropy,const Wide &u,const Normal &n)
{
   if(law.euler) return Eta(law,entropy,u)*(u[1]*n[0]+u[2]*n[1])/u[0];
   if(!law.buckley) return Eta(law,entropy,u)*n[0];
   // Integrate q' from zero. Subdivision resolves the arctangent transition
   // and rational flux on the full range of both Riemann problems.
   static const auto rule=[]
   {
      mfem::IntegrationRule r;
      mfem::QuadratureFunctions1D::GaussLegendre(16,&r);
      return r;
   }();
   const int pieces=std::max(1,int(std::ceil(std::abs(u[0])*8)));
   long double sum=0;
   for(int k=0;k<pieces;++k)
      for(int i=0;i<rule.GetNPoints();++i)
      {
         const auto &q=rule.IntPoint(i);
         const long double z=u[0]*(k+q.x)/pieces;
         const long double derivative=entropy==Entropy::Square?z:
            std::atan(20*(z-(entropy==Entropy::ShiftedPhi?1:0)));
         const long double denominator=5*z*z-2*z+1;
         sum+=q.weight*derivative*8*z*(1-z)/(denominator*denominator);
      }
   return n[0]*u[0]*sum/pieces;
}

// A scalar value and derivatives in two independent directions. The mixed
// derivative gives Hessian bilinear forms without differencing flux values.
struct Jet
{
   double v=0,x=0,y=0,xy=0;
   Jet(double value=0,double a=0,double b=0,double ab=0):v(value),x(a),y(b),xy(ab) {}
};
inline Jet operator+(Jet a,Jet b) { return {a.v+b.v,a.x+b.x,a.y+b.y,a.xy+b.xy}; }
inline Jet operator-(Jet a,Jet b) { return {a.v-b.v,a.x-b.x,a.y-b.y,a.xy-b.xy}; }
inline Jet operator*(Jet a,Jet b)
{ return {a.v*b.v,a.x*b.v+a.v*b.x,a.y*b.v+a.v*b.y,a.xy*b.v+a.x*b.y+a.y*b.x+a.v*b.xy}; }
inline Jet operator/(Jet a,Jet b)
{
   const double r=1/b.v;
   return a*Jet(r,-b.x*r*r,-b.y*r*r,(2*b.x*b.y*r-b.xy)*r*r);
}
inline std::array<Jet,4> FluxJet(const Physics &law,const State &u,const State &a,
                               const State &b,const State &ab,int direction)
{
   std::array<Jet,4> j;
   for(int c=0;c<4;++c) j[c]={u[c],a[c],b[c],ab[c]};
   const auto r=j[0];
   if(!law.euler)
      return {law.buckley?4*r*r/(4*r*r+(1-r)*(1-r)):r,0,0,0};
   if(!Finite(u)||u[0]<=0) throw std::domain_error("nonpositive CK density");
   const auto p=(law.gamma-1)*(j[3]-(j[1]*j[1]+j[2]*j[2])/(2*r));
   const auto v=j[direction+1]/r;
   return {j[direction+1],v*j[1]+(direction==0?p:0),v*j[2]+(direction==1?p:0),(j[3]+p)*v};
}

struct TaylorState
{
   State old{},first{},second{};
   State At(double t) const
   {
      State value;
      for(int c=0;c<4;++c) value[c]=old[c]+t*(first[c]+t*second[c]/2);
      return value;
   }
   State AverageFlux(const Physics &law,int d,double dt) const
   {
      const auto jet=FluxJet(law,old,first,first,second,d);
      State value;
      for(int c=0;c<4;++c) value[c]=jet[c].v+dt*(jet[c].x/2+dt*jet[c].xy/6);
      return value;
   }
};
inline TaylorState CK(const Physics &law,const State &u,const std::array<State,2> &gradient,
                      const std::array<std::array<State,2>,2> &hessian,int dim)
{
   TaylorState t; t.old=u;
   std::array<State,2> dt_gradient{};
   for(int d=0;d<dim;++d)
      for(int k=0;k<dim;++k)
      {
         const auto flux=FluxJet(law,u,gradient[d],gradient[k],hessian[d][k],d);
         for(int c=0;c<4;++c)
         {
            if(k==0) t.first[c]-=flux[c].x;
            dt_gradient[k][c]-=flux[c].xy;
         }
      }
   for(int d=0;d<dim;++d)
   {
      const auto flux=FluxJet(law,u,gradient[d],t.first,dt_gradient[d],d);
      for(int c=0;c<4;++c) t.second[c]-=flux[c].xy;
   }
   return t;
}

inline double CFLRoot(Method method)
{
   double lo=0,hi=1;
   for(int i=0;i<60;++i)
   {
      const auto t=(lo+hi)/2;
      const auto p=1+t/2+t*t/6;
      const auto w=t*t*(1.0/3+t/4+t*t/20);
      if(t*(2*p-1+w+t*p*p)<=1) lo=t; else hi=t;
   }
   return lo;
}
}
