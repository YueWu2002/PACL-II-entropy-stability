#pragma once
#include "pp/quadrature.hpp"
#include <vector>
#include <cmath>

namespace pp
{
inline std::vector<double> VertexHats(mfem::Geometry::Type geometry,
                                      const mfem::IntegrationPoint &q)
{
   if (geometry==mfem::Geometry::SEGMENT) { return {1-q.x,q.x}; }
   if (geometry==mfem::Geometry::TRIANGLE) { return {1-q.x-q.y,q.x,q.y}; }
   if (geometry==mfem::Geometry::SQUARE)
   { return {(1-q.x)*(1-q.y),q.x*(1-q.y),q.x*q.y,(1-q.x)*q.y}; }
   throw std::invalid_argument("unsupported hat geometry");
}
struct CellPoint
{
   double weight;
   mfem::Vector location, shape;
   mfem::DenseMatrix gradient;
   std::vector<double> hats;
   mfem::IntegrationPoint reference;
};
// Geometry is fixed throughout a run. Cache physical moments once; do not
// substitute equal vertex masses for distorted bilinear quadrilaterals.
struct CellData
{
   double volume=0;
   mfem::DenseMatrix mass, hat_moments;
   mfem::Vector mean_moments, hat_masses;
   std::vector<CellPoint> points;

   CellData(const mfem::FiniteElement &fe,mfem::ElementTransformation &map,int p,int extra=0)
   {
      const auto geom=fe.GetGeomType();
      const int nd=fe.GetDof(),dim=fe.GetDim();
      auto rule=VolumeRule(geom,p,extra);
      const int nh=static_cast<int>(VertexHats(geom,rule.IntPoint(0)).size());
      mass.SetSize(nd); mass=0.0;
      hat_moments.SetSize(nh,nd); hat_moments=0.0;
      mean_moments.SetSize(nd); mean_moments=0.0;
      hat_masses.SetSize(nh); hat_masses=0.0;
      points.reserve(rule.GetNPoints());
      for(int iq=0;iq<rule.GetNPoints();++iq)
      {
         const auto &q=rule.IntPoint(iq);
         map.SetIntPoint(&q);
         CellPoint node;
         node.reference=q;
         node.weight=q.weight*map.Weight();
         if(!(node.weight>0)&&std::isfinite(node.weight))
         { throw std::domain_error("nonpositive physical quadrature weight"); }
         if(!std::isfinite(node.weight)) { throw std::domain_error("nonfinite cell geometry"); }
         node.location.SetSize(dim); map.Transform(q,node.location);
         node.shape.SetSize(nd); fe.CalcShape(q,node.shape);
         node.gradient.SetSize(nd,dim); fe.CalcPhysDShape(map,node.gradient);
         node.hats=VertexHats(geom,q);
         volume+=node.weight;
         for(int i=0;i<nd;++i)
         {
            mean_moments[i]+=node.weight*node.shape[i];
            for(int j=0;j<nd;++j)
            { mass(i,j)+=node.weight*node.shape[i]*node.shape[j]; }
         }
         for(int a=0;a<nh;++a)
         {
            hat_masses[a]+=node.weight*node.hats[a];
            for(int i=0;i<nd;++i)
            { hat_moments(a,i)+=node.weight*node.hats[a]*node.shape[i]; }
         }
         points.push_back(std::move(node));
      }
      // ElementTransformation retains an integration-point pointer; do not
      // leave it pointing into the temporary integration rule after return.
      map.SetIntPoint(nullptr);
   }
};
}
