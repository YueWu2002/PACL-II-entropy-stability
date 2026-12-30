#pragma once
#include "mfem.hpp"
#include <array>
#include <stdexcept>
#include <vector>

namespace pp::output
{
inline int CellShape(mfem::Geometry::Type geometry)
{
   if(geometry==mfem::Geometry::SEGMENT) return 0;
   if(geometry==mfem::Geometry::TRIANGLE) return 1;
   if(geometry==mfem::Geometry::SQUARE) return 2;
   throw std::invalid_argument("unsupported Tecplot DG geometry");
}
// CGNS complete Lagrange ordering: vertices, oriented edge interiors, then
// recursively ordered interior vertices/edges. No serendipity truncation.
inline std::vector<mfem::IntegrationPoint> CGNSNodes(int shape,int p)
{
   if(p<1||p>4||shape<0||shape>2) throw std::invalid_argument("native DG supports BAR/Pk TRI/Qk QUAD, 1<=k<=4");
   std::vector<mfem::IntegrationPoint> nodes;
   auto add=[&](double x,double y){mfem::IntegrationPoint ip;ip.Set2(x,y);nodes.push_back(ip);};
   std::vector<std::array<double,2>> vertices;
   if(shape==0) vertices={{0,0},{1,0}};
   else if(shape==1) vertices={{0,0},{1,0},{0,1}};
   else vertices={{0,0},{1,0},{1,1},{0,1}};
   for(auto v:vertices) add(v[0],v[1]);
   const int edges=shape==0?1:vertices.size();
   for(int e=0;e<edges;++e) for(int i=1;i<p;++i)
   {
      double s=double(i)/p;auto a=vertices[e],b=vertices[(e+1)%vertices.size()];
      add((1-s)*a[0]+s*b[0],(1-s)*a[1]+s*b[1]);
   }
   if(shape==1&&p==3) add(1.0/3,1.0/3);
   if(shape==1&&p==4)
      for(const auto &ip:CGNSNodes(1,1)) add((1+ip.x)/4,(1+ip.y)/4);
   if(shape==2&&p==2) add(0.5,0.5);
   if(shape==2&&p>=3)
      for(const auto &ip:CGNSNodes(2,p-2)) add((1+(p-2)*ip.x)/p,(1+(p-2)*ip.y)/p);
   return nodes;
}
}
