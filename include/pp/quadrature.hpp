#pragma once
#include "mfem.hpp"
#include <stdexcept>

namespace pp
{
// Use the actual MFEM triangle rule and tensor Gauss rules elsewhere.
inline mfem::IntegrationRule VolumeRule(mfem::Geometry::Type geometry, int p, int extra=0)
{
   if (p < 1) { throw std::invalid_argument("vertex hats require p >= 1"); }
   mfem::IntegrationRule line;
   const int nline=p+1+extra;
   mfem::QuadratureFunctions1D::GaussLegendre(nline, &line);
   if (geometry == mfem::Geometry::SEGMENT) { return line; }
   if (geometry != mfem::Geometry::TRIANGLE && geometry != mfem::Geometry::SQUARE)
   { throw std::invalid_argument("unsupported geometry"); }
   if(geometry==mfem::Geometry::TRIANGLE)
   {
      const auto &rule=mfem::IntRules.Get(geometry,2*(p+extra));
      for(int q=0;q<rule.GetNPoints();++q)
         if(!(rule.IntPoint(q).weight>0))
            throw std::domain_error("triangle rule must have positive weights");
      return rule;
   }
   mfem::IntegrationRule result(nline*nline);
   int n = 0;
   for (int i=0; i<nline; ++i)
      for (int j=0; j<nline; ++j)
      {
         const auto &a=line.IntPoint(i), &b=line.IntPoint(j);
         auto &q=result.IntPoint(n++);
         q.Set2(a.x, b.x);
         q.weight=a.weight*b.weight;
      }
   return result;
}
}
