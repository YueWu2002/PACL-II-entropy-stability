#pragma once
#include "pp/euler.hpp"
#include <vector>

namespace pp
{
enum class PatchMethod { PointValues, WeightedMeans };
struct PatchMember
{
   double mass;
   State weighted_mean;
   std::vector<State> volume_values;
};
struct PatchResult
{
   State centre{};
   double theta=1;
   std::vector<State> corrected_means;
};
// Algebra on a complete patch. The distributed caller must assemble/reduce
// every incident member (including vertex-only neighbours) before calling.
inline PatchResult LimitPatch(const std::vector<PatchMember> &members,
                              PatchMethod method,double epsilon=1e-13,double gamma=1.4)
{
   if(members.empty()||!(epsilon>0)||!std::isfinite(epsilon)||!(gamma>1)) throw std::invalid_argument("invalid patch");
   PatchResult result;
   double mass=0;
   for(const auto &member:members)
   {
      if(!(member.mass>0)||!std::isfinite(member.mass)||!Finite(member.weighted_mean))
         throw std::domain_error("invalid patch moment");
      mass+=member.mass;
      for(int j=0;j<4;++j) result.centre[j]+=member.mass*member.weighted_mean[j];
   }
   if(!std::isfinite(mass)) throw std::domain_error("nonfinite patch mass");
   for(double &v:result.centre) v/=mass;
   if(!Admissible(result.centre)) throw std::domain_error("reject step: inadmissible raw hat average");
   if(result.centre[0]<epsilon||InternalEnergy(result.centre)<epsilon/(gamma-1))
      throw std::domain_error("reject step: raw hat average below absolute threshold");
   std::vector<State> targets;
   for(const auto &member:members)
   {
      if(method==PatchMethod::WeightedMeans) targets.push_back(member.weighted_mean);
      else
      {
         if(member.volume_values.empty()) throw std::invalid_argument("missing method1 nodes");
         targets.insert(targets.end(),member.volume_values.begin(),member.volume_values.end());
      }
   }
   constexpr double inward=1-32*2.2204460492503131e-16;
   const double rho_floor=epsilon;
   // First a common density coefficient, then a common energy coefficient.
   double density_theta=1;
   for(const auto &v:targets)
   {
      if(!Finite(v)) throw std::domain_error("nonfinite patch target");
      if(v[0]<rho_floor)
         density_theta=std::min(density_theta,inward*(result.centre[0]-rho_floor)/(result.centre[0]-v[0]));
   }
   const double qm=InternalEnergy(result.centre),floor=epsilon/(gamma-1);
   double energy_theta=1;
   for(const auto &v:targets)
   {
      const double q=InternalEnergy(Blend(result.centre,v,density_theta));
      if(!std::isfinite(q)) throw std::domain_error("nonfinite patch energy");
      if(q<floor) energy_theta=std::min(energy_theta,inward*(qm-floor)/(qm-q));
   }
   result.theta=density_theta*energy_theta;
   for(const auto &member:members)
      result.corrected_means.push_back(Blend(result.centre,member.weighted_mean,result.theta));
   return result;
}
// Recombine each incident patch's corrected weighted cell state. This need
// not equal the raw cell mean: only the sum over all cells is conserved.
inline State RecombinedMean(const std::vector<double> &masses,
                            const std::vector<State> &corrected,double volume)
{
   if(masses.size()!=corrected.size()||!(volume>0)) throw std::invalid_argument("invalid cell moments");
   State mean{};
   for(std::size_t a=0;a<masses.size();++a)
      for(int j=0;j<4;++j) mean[j]+=masses[a]*corrected[a][j]/volume;
   if(!Admissible(mean)) throw std::domain_error("invalid recombined cell mean");
   return mean;
}
// For a partition-of-unity nodal basis, apply this to each coefficient.
// It is the manuscript's mean translation followed by mean-preserving scaling.
inline State ShiftAndScale(const State &raw,const State &raw_mean,
                           const State &new_mean,double theta)
{
   State value{};
   for(int j=0;j<4;++j) value[j]=new_mean[j]+theta*(raw[j]-raw_mean[j]);
   return value;
}
}
