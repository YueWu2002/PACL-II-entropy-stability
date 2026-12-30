#pragma once
#include "pp/euler.hpp"
#include "mfem.hpp"
namespace pp
{
// Schardin is evolved on y>=0. Both y=0 (symmetry) and y=height
// are inviscid slip walls; only the right boundary is extrapolated.
struct WedgeBoundary
{
   double length,height;
   bool schardin;
   State inflow;
   enum Kind { Inflow, Outflow, Slip, MovingShock };
   Kind Classify(const mfem::Vector &x,const Normal &normal) const
   {
      if(!schardin&&std::abs(x[1]-height)<1e-10) return MovingShock;
      if(x[0]<1e-12&&normal[0]<-0.5) return Inflow;
      if(std::abs(x[0]-length)<1e-10) return Outflow;
      if(!schardin&&(std::abs(std::abs(x[1])-height)<1e-10||std::abs(x[1])<1e-10)) return Outflow;
      return Slip;
   }
   State operator()(const State &inside,const mfem::Vector &x,const Normal &normal,double time) const
   {
      const auto kind=Classify(x,normal);
      if(kind==Inflow) return inflow;
      if(kind==MovingShock) return x[0]<3.4+10*time?inflow:State{1.4,0,0,2.5};
      auto outside=inside;
      if(kind==Slip)
      {
         const double mn=inside[1]*normal[0]+inside[2]*normal[1];
         outside[1]-=2*mn*normal[0];outside[2]-=2*mn*normal[1];
      }
      return outside;
   }
};
}
