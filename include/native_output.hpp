#pragma once
#include "ldg_density.hpp"
#include "pp/tecplot_nodes.hpp"
#include "pp/line_plot_order.hpp"
#include "TECIO.h"
#include <filesystem>
#include <fstream>
#include <numeric>
#include <limits>
#include <cstdlib>

namespace pp::output
{
inline void TecCheck(int error,const char *operation)
{
   if(error) throw std::runtime_error(std::string("TecIO ")+operation+" failed: "+std::to_string(error));
}
inline float ToFloat(double value)
{
   if(!std::isfinite(value)||std::abs(value)>std::numeric_limits<float>::max())
      throw std::domain_error("nonfinite or out-of-range Float32 output");
   return static_cast<float>(value);
}
inline float FloatFloor(double epsilon)
{
   float result=ToFloat(epsilon);
   if(double(result)<epsilon) result=std::nextafter(result,std::numeric_limits<float>::infinity());
   return result;
}
struct NativeSection
{
   int shape=0,order=0,variables=0;
   // Node-major values, cells contiguous in CGNS order, private node IDs.
   std::vector<float> values;
};
inline std::string Variables(int dim,bool euler)
{
   std::string names=dim==1?"X":"X Y";
   if(!euler) return names+" U";
   return names+(dim==1?" Density Vx Pressure Schlieren":" Density Vx Vy Pressure Schlieren");
}
inline void WriteNative(const std::string &path,const std::vector<NativeSection> &sections,
                        int dim,bool euler,double time)
{
   if(std::filesystem::exists(path)) throw std::runtime_error("refusing to overwrite high-order output: "+path);
   void *file=nullptr;
   TecCheck(tecFileWriterOpen(path.c_str(),"Discontinuous DG polynomials",Variables(dim,euler).c_str(),
      FILEFORMAT_SZL,FILETYPE_FULL,1,nullptr,&file),"open");
   try
   {
      for(const auto &section:sections)
      {
         if(section.values.empty()) continue;
         const int nv=section.variables,np=CGNSNodes(section.shape,section.order).size();
         const int64_t nn=section.values.size()/nv,ne=nn/np;
         if(nn*np==0||section.values.size()%nv||nn%np||nn>INT32_MAX)
            throw std::runtime_error("invalid or oversized native section");
         int32_t shape=section.shape,order=section.order,basis=0,zone=0;
         std::vector<int32_t> location(nv,1),types(nv,1),map(nn);
         const std::string title=std::string(shape==0?"BAR":shape==1?"TRI":"QUAD")+std::to_string(order);
         TecCheck(tecZoneCreateFEMixed(file,title.c_str(),nn,1,&shape,&order,&basis,&ne,
            types.data(),nullptr,location.data(),nullptr,0,0,0,&zone),"create FEMixed");
         TecCheck(tecZoneSetUnsteadyOptions(file,zone,time,1),"time");
         std::vector<int32_t> nodes(nn);
         std::iota(nodes.begin(),nodes.end(),0);
         std::iota(map.begin(),map.end(),1);
         if(dim==1)
         {
            LinePlotOrder sorted(nn,np,[&](int i){return section.values[std::size_t(i)*nv];});
            nodes=std::move(sorted.nodes);
            map=std::move(sorted.connectivity);
         }
         std::vector<float> column(nn);
         for(int v=0;v<nv;++v)
         {
            for(int64_t i=0;i<nn;++i) column[i]=section.values[std::size_t(nodes[i])*nv+v];
            TecCheck(tecZoneVarWriteFloatValues(file,zone,v+1,0,nn,column.data()),"Float32 values");
         }
         TecCheck(tecZoneNodeMapWrite32(file,zone,0,1,nn,map.data()),"private connectivity");
      }
      TecCheck(tecFileWriterClose(&file),"close");
   }
   catch(...) {if(file) tecFileWriterClose(&file);throw;}
}
inline std::vector<NativeSection> SampleNative(mfem::Mesh &mesh,mfem::FiniteElementSpace &space,
   const std::vector<Coefficients> &state,const std::vector<Coefficients> &gradient,
   bool euler,double gamma,double epsilon)
{
   const int dim=mesh.Dimension(),nv=dim+(euler?dim+3:1);
   std::vector<NativeSection> sections;
   for(int shape=0;shape<3;++shape) for(int p=1;p<=4;++p) sections.push_back({shape,p,nv,{}});
   for(int e=0;e<mesh.GetNE();++e)
   {
      const auto &fe=*space.GetFE(e);const int nd=fe.GetDof(),p=fe.GetOrder();
      const int shape=CellShape(fe.GetGeomType());const auto nodes=CGNSNodes(shape,p);
      if(nd!=int(nodes.size())) throw std::invalid_argument("DG space is not a complete supported Lagrange space");
      auto &section=sections[shape*4+p-1];auto &map=*mesh.GetElementTransformation(e);
      mfem::Vector basis(nd),x(dim);
      for(const auto &ip:nodes)
      {
         fe.CalcShape(ip,basis);map.Transform(ip,x);
         for(int d=0;d<dim;++d) section.values.push_back(ToFloat(x[d]));
         if(!euler)
         {
            double u=0;for(int i=0;i<nd;++i) u+=basis[i]*state[e][i];
            section.values.push_back(ToFloat(u));continue;
         }
         const State u=Evaluate(state[e],basis);
         if(!Finite(u)) throw std::domain_error("nonfinite conserved output node");
         const double rho=std::max(u[0],epsilon);
         const double pressure=std::max((gamma-1)*(u[3]-0.5*(u[1]*u[1]+u[2]*u[2])/rho),epsilon);
         section.values.push_back(std::max(ToFloat(rho),FloatFloor(epsilon)));
         for(int d=0;d<dim;++d) section.values.push_back(ToFloat(u[d+1]/rho));
         section.values.push_back(std::max(ToFloat(pressure),FloatFloor(epsilon)));
         double norm=0;
         for(int d=0;d<dim;++d)
         {
            double q=0;for(int i=0;i<nd;++i) q+=basis[i]*gradient[e][d*nd+i];
            norm=std::hypot(norm,q);
         }
         section.values.push_back(ToFloat(std::log10(1+norm)));
      }
   }
   return sections;
}
inline void SaveCheckpoint(const std::string &prefix,mfem::ParMesh &mesh,
   mfem::ParFiniteElementSpace &space,const std::vector<Coefficients> &state,
   const std::vector<Coefficients> &gradient,double time,bool euler,double gamma,double epsilon)
{
   const std::string stem=prefix+".rank"+std::to_string(mesh.GetMyRank());
   for(const auto &suffix:{".mesh",".dg",".json"})
      if(std::filesystem::exists(stem+suffix)) throw std::runtime_error("checkpoint exists: "+stem+suffix);
   std::ofstream geom(stem+".mesh");geom<<std::setprecision(17);mesh.Print(geom);
   std::ofstream data(stem+".dg",std::ios::binary);
   auto put=[&](auto value){data.write(reinterpret_cast<const char*>(&value),sizeof(value));};
   data.write("PPDG0001",8);put(std::uint32_t(0x01020304));put(std::uint32_t(mesh.GetNE()));
   for(int e=0;e<mesh.GetNE();++e)
   {
      put(std::uint32_t(space.GetFE(e)->GetOrder()));put(std::uint32_t(state[e].size()));
      data.write(reinterpret_cast<const char*>(state[e].data()),state[e].size()*sizeof(double));
      const std::uint32_t count=euler?gradient[e].size():0;put(count);
      if(count) data.write(reinterpret_cast<const char*>(gradient[e].data()),count*sizeof(double));
   }
   std::ofstream meta(stem+".json");
   meta<<std::setprecision(17)<<"{\"schema\":1,\"rank\":"<<mesh.GetMyRank()<<",\"ranks\":"<<mesh.GetNRanks()
       <<",\"dimension\":"<<mesh.Dimension()<<",\"time\":"<<time<<",\"euler\":"<<(euler?"true":"false")
       <<",\"gamma\":"<<gamma<<",\"epsilon\":"<<epsilon<<",\"fec\":\""<<space.FEColl()->Name()
       <<"\",\"layout\":\"component-major float64; LDG gradient stored at output time\"}\n";
   geom.flush();data.flush();meta.flush();
   if(!geom||!data||!meta) throw std::runtime_error("checkpoint write failed");
}
inline void Export(const std::string &prefix,mfem::ParMesh &mesh,mfem::ParFiniteElementSpace &space,
   const std::vector<Coefficients> &state,double time,bool euler,double gamma,double epsilon,
   const BoundaryState &boundary)
{
   auto gradient=euler?DensityGradient(mesh,space,state,time,gamma,boundary):std::vector<Coefficients>{};
   SaveCheckpoint(prefix,mesh,space,state,gradient,time,euler,gamma,epsilon);
   auto sections=SampleNative(mesh,space,state,gradient,euler,gamma,epsilon);
   const int rank=mesh.GetMyRank(),ranks=mesh.GetNRanks();
   for(auto &section:sections)
   {
      if(section.values.size()>INT_MAX) throw std::overflow_error("MPI output section exceeds INT_MAX");
      int count=section.values.size();std::vector<int> counts(ranks),offsets(ranks);
      MPI_Allgather(&count,1,MPI_INT,counts.data(),1,MPI_INT,mesh.GetComm());
      int64_t total=0;
      for(int r=0;r<ranks;++r)
      {
         if(total+counts[r]>INT_MAX) throw std::overflow_error("MPI output gather exceeds INT_MAX");
         offsets[r]=total;total+=counts[r];
      }
      std::vector<float> gathered(rank==0?total:0);
      MPI_Gatherv(section.values.data(),count,MPI_FLOAT,gathered.data(),counts.data(),offsets.data(),
         MPI_FLOAT,0,mesh.GetComm());
      if(rank==0) section.values=std::move(gathered);
   }
   if(rank==0) WriteNative(prefix+".szplt",sections,mesh.Dimension(),euler,time);
}
inline bool Requested()
{
   const char *value=std::getenv("PP_HIGH_ORDER_OUTPUT");return value&&std::string(value)=="1";
}
inline std::string GlobalPrefix(std::string per_rank)
{
   const auto pos=per_rank.rfind(".rank");
   if(pos==std::string::npos) throw std::invalid_argument("expected rank-local output path");
   auto end=pos+5;while(end<per_rank.size()&&std::isdigit(static_cast<unsigned char>(per_rank[end]))) ++end;
   per_rank.erase(pos,end-pos);return per_rank+".dg";
}
inline void EulerExport(const std::string &path,mfem::ParMesh &mesh,mfem::ParFiniteElementSpace &space,
   const std::vector<Coefficients> &state,double time,double gamma,double epsilon,const BoundaryState &boundary)
{
   if(Requested()) Export(GlobalPrefix(path),mesh,space,state,time,true,gamma,epsilon,boundary);
}
inline void ScalarExport(const std::string &path,mfem::ParMesh &mesh,mfem::ParFiniteElementSpace &space,
   const std::vector<Coefficients> &state,double time)
{
   if(Requested()) Export(GlobalPrefix(path),mesh,space,state,time,false,0,0,{});
}
}
