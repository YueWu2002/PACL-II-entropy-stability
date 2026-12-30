#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace pp::output
{
// Private nodes arrive in contiguous CGNS element blocks (endpoints first).
// The node table follows X; each connectivity block retains its CGNS order.
struct LinePlotOrder
{
   std::vector<int32_t> cells,nodes,connectivity;

   template<class Coordinate>
   LinePlotOrder(int count,int width,Coordinate x)
      :cells(count/width),nodes(count),connectivity(count)
   {
      if(width<2||count%width) throw std::invalid_argument("incomplete line element");
      std::iota(cells.begin(),cells.end(),0);
      auto left=[&](int e){return std::min(x(e*width),x(e*width+1));};
      std::stable_sort(cells.begin(),cells.end(),[&](int a,int b){return left(a)<left(b);});
      int begin=0;
      for(int e:cells)
      {
         auto first=nodes.begin()+begin;
         std::iota(first,first+width,e*width);
         std::stable_sort(first,first+width,[&](int a,int b){return x(a)<x(b);});
         for(int i=0;i<width;++i) connectivity[begin+first[i]%width]=begin+i+1;
         begin+=width;
      }
      if(!std::is_sorted(nodes.begin(),nodes.end(),[&](int a,int b){return x(a)<x(b);}))
         throw std::runtime_error("overlapping 1D plotting cells");
   }
};
}
