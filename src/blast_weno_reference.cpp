#include "pp/blast_wave.hpp"
#include "pp/weno5.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace
{
using pp::State;
using Grid=std::vector<State>;
constexpr double gas_gamma=pp::blast_gamma;
constexpr double cfl=0.4;
constexpr pp::Normal normal{1,0};

struct RoeBasis
{
   double velocity,enthalpy,sound;

   RoeBasis(const State &left,const State &right)
   {
      const double a=std::sqrt(left[0]),b=std::sqrt(right[0]);
      auto h=[](const State &u) { return (u[3]+(gas_gamma-1)*pp::InternalEnergy(u))/u[0]; };
      velocity=(left[1]/a+right[1]/b)/(a+b);
      enthalpy=(a*h(left)+b*h(right))/(a+b);
      sound=std::sqrt((gas_gamma-1)*(enthalpy-0.5*velocity*velocity));
   }

   std::array<double,3> Project(const State &u) const
   {
      const double acoustic=(gas_gamma-1)*(u[3]-velocity*u[1]+0.5*velocity*velocity*u[0])/(sound*sound);
      const double momentum=(u[1]-velocity*u[0])/sound;
      return {0.5*(acoustic-momentum),u[0]-acoustic,0.5*(acoustic+momentum)};
   }

   State Recover(const std::array<double,3> &w) const
   {
      const double acoustic=w[0]+w[2],difference=w[2]-w[0],mass=acoustic+w[1];
      return {mass,velocity*mass+sound*difference,0,
              enthalpy*acoustic+0.5*velocity*velocity*w[1]+velocity*sound*difference};
   }
};

State Ghost(const Grid &u,int i)
{
   const int n=u.size();
   if(i>=0&&i<n) return u[i];
   auto state=u[i<0?-1-i:2*n-1-i];
   state[1]=-state[1];
   return state;
}

struct Bounds
{
   double density=INFINITY,pressure=INFINITY,speed=0;
};

Bounds Inspect(const Grid &u)
{
   Bounds bounds;
   for(const auto &v:u)
   {
      const double p=(gas_gamma-1)*pp::InternalEnergy(v);
      if(!(p>0)||!std::isfinite(p)) return {-INFINITY,-INFINITY,INFINITY};
      bounds.density=std::min(bounds.density,v[0]);
      bounds.pressure=std::min(bounds.pressure,p);
      bounds.speed=std::max(bounds.speed,std::abs(v[1]/v[0])+std::sqrt(gas_gamma*p/v[0]));
   }
   return bounds;
}

class FDSolver
{
   Grid extended,plus,minus,flux;
public:
   explicit FDSolver(int n):extended(n+6),plus(n+6),minus(n+6),flux(n+1) {}

   void EulerUpdate(const Grid &u,double dt_over_dx,double speed,Grid &next)
   {
      const int n=u.size();
      for(int j=0;j<n+6;++j)
      {
         const auto point=Ghost(u,j-3);
         const auto physical=pp::EulerFlux(point,normal,gas_gamma);
         extended[j]=point;
         for(int c:{0,1,3})
         {
            plus[j][c]=0.5*(physical[c]+speed*point[c]);
            minus[j][c]=0.5*(physical[c]-speed*point[c]);
         }
      }
      for(int f=0;f<=n;++f)
      {
         const int j=f+2;
         const RoeBasis basis(extended[j],extended[j+1]);
         std::array<std::array<double,3>,5> a,b;
         for(int k=0;k<5;++k)
         {
            a[k]=basis.Project(plus[j-2+k]);
            b[k]=basis.Project(minus[j+3-k]);
         }
         std::array<double,3> projected{};
         for(int c=0;c<3;++c)
            projected[c]=pp::Weno5(a[0][c],a[1][c],a[2][c],a[3][c],a[4][c])+
                         pp::Weno5(b[0][c],b[1][c],b[2][c],b[3][c],b[4][c]);
         flux[f]=basis.Recover(projected);
      }
      // At reflecting walls the mass and energy flux vanish by symmetry.
      for(int f:{0,n}) flux[f][0]=flux[f][3]=0;
      for(int i=0;i<n;++i)
         for(int c:{0,1,3}) next[i][c]=u[i][c]-dt_over_dx*(flux[i+1][c]-flux[i][c]);
   }
};

long double Integral(const Grid &u,int component)
{
   long double sum=0;
   for(const auto &v:u) sum+=v[component];
   return sum/u.size();
}
}

int main(int argc,char **argv)
{
   try
   {
      if(argc!=4) throw std::invalid_argument("usage: blast_weno_reference N T fresh_output_directory");
      const int n=std::stoi(argv[1]);
      const double target=std::stod(argv[2]);
      const std::filesystem::path out=argv[3];
      if(n<8||!std::isfinite(target)||target<=0) throw std::invalid_argument("invalid grid or final time");
      if(!std::filesystem::create_directories(out)) throw std::runtime_error("reference output already exists");
      const double dx=1./n;
      Grid u(n),a(n),b(n),trial(n);
      for(int i=0;i<n;++i) u[i]=pp::BlastInitial((i+0.5)*dx);
      const long double mass=Integral(u,0),energy=Integral(u,3);
      auto bounds=Inspect(u);
      double min_rho=bounds.density,min_pressure=bounds.pressure,time=0;
      int steps=0,rejected=0;
      FDSolver solver(n);
      while(time<target)
      {
         const double remaining=target-time;
         double dt=std::min(remaining,cfl*dx/bounds.speed);
         for(int retry=0;;++retry)
         {
            if(!(time+dt>time)||retry==48)
               throw std::runtime_error("FD-WENO5 exhausted retries at time "+std::to_string(time));
            solver.EulerUpdate(u,dt/dx,bounds.speed,a);
            const auto first=Inspect(a);
            if(first.pressure>0)
            {
               solver.EulerUpdate(a,dt/dx,first.speed,b);
               for(int i=0;i<n;++i) b[i]=pp::Blend(u[i],b[i],0.25);
               const auto second=Inspect(b);
               if(second.pressure>0)
               {
                  solver.EulerUpdate(b,dt/dx,second.speed,trial);
                  for(int i=0;i<n;++i) trial[i]=pp::Blend(u[i],trial[i],2./3.);
                  const auto last=Inspect(trial);
                  if(last.pressure>0)
                  {
                     min_rho=std::min({min_rho,first.density,second.density,last.density});
                     min_pressure=std::min({min_pressure,first.pressure,second.pressure,last.pressure});
                     bounds=last;
                     u.swap(trial);
                     break;
                  }
               }
            }
            ++rejected;
            dt/=2;
         }
         time=dt==remaining?target:time+dt;
         ++steps;
      }
      const long double mass_residual=Integral(u,0)-mass,energy_residual=Integral(u,3)-energy;
      if(std::abs(mass_residual)>1e-9L||std::abs(energy_residual)>1e-7L)
         throw std::runtime_error("reflecting-wall mass or energy conservation failed");
      std::ofstream profile(out/"profile.csv"),record(out/"verification.json");
      profile.exceptions(std::ios::failbit|std::ios::badbit);
      record.exceptions(std::ios::failbit|std::ios::badbit);
      profile<<"X,Density,MomentumX,Energy,VelocityX,Pressure\n"<<std::setprecision(17);
      for(int i=0;i<n;++i)
         profile<<(i+0.5)*dx<<','<<u[i][0]<<','<<u[i][1]<<','<<u[i][3]<<','
                <<u[i][1]/u[i][0]<<','<<(gas_gamma-1)*pp::InternalEnergy(u[i])<<'\n';
      record<<std::setprecision(17)<<"{\"points\":"<<n<<",\"time\":"<<time
            <<",\"method\":\"characteristic Jiang-Shu FD-WENO5, global LF, SSPRK3\""
            <<",\"cfl\":"<<cfl<<",\"weno_epsilon\":1e-6,\"steps\":"<<steps
            <<",\"rejected_steps\":"<<rejected<<",\"minimum_density\":"<<min_rho
            <<",\"minimum_pressure\":"<<min_pressure<<",\"mass_residual\":"<<mass_residual
            <<",\"energy_residual\":"<<energy_residual<<"}\n";
      profile.close();
      record.close();
      std::cout<<"Blast FD-WENO5 reached "<<time<<" in "<<steps<<" accepted steps ("<<rejected<<" retries)\n";
   }
   catch(const std::exception &e) { std::cerr<<e.what()<<'\n';return 1; }
}
