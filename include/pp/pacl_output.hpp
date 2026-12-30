#pragma once
#include "pp/pacl_stepper.hpp"
#include "native_output.hpp"
#include <filesystem>
#include <fstream>
#include <numeric>

namespace pp::pacl
{
using Columns=std::vector<std::vector<double>>;
inline void Tec(int status,const char *what)
{
   if(status) throw std::runtime_error(std::string("TecIO: ")+what+" ("+std::to_string(status)+")");
}

// Round to the storage precision before passing the data to TecIO.
inline void WriteColumns(void *file,int zone,const Columns &columns)
{
   for(std::size_t v=0;v<columns.size();++v)
   {
      std::vector<float> data;
      data.reserve(columns[v].size());
      for(double value:columns[v]) data.push_back(output::ToFloat(value));
      Tec(tecZoneVarWriteFloatValues(file,zone,v+1,0,data.size(),data.data()),"write Float32");
   }
}

inline void CheckColumns(void *file,int zone,const Columns &columns,int nodal,double time)
{
   double stored=0;
   Tec(tecZoneGetSolutionTime(file,zone,&stored),"read time");
   if(stored!=time) throw std::runtime_error("wrong solution time");
   for(std::size_t v=0;v<columns.size();++v)
   {
      int32_t type=0,location=0;
      int64_t count=0;
      Tec(tecZoneVarGetType(file,zone,v+1,&type),"read precision");
      Tec(tecZoneVarGetValueLocation(file,zone,v+1,&location),"read location");
      Tec(tecZoneVarGetNumValues(file,zone,v+1,&count),"read count");
      if(type!=1||location!=(int(v)<nodal)||count!=int64_t(columns[v].size()))
         throw std::runtime_error("incorrect Tecplot field metadata");
      std::vector<float> values(count);
      Tec(tecZoneVarGetFloatValues(file,zone,v+1,1,count,values.data()),"read Float32");
      for(int64_t i=0;i<count;++i)
         if(values[i]!=output::ToFloat(columns[v][i])) throw std::runtime_error("incorrect Tecplot value");
   }
}

inline void WriteSZL(const std::filesystem::path &path,const char *title,
                     const std::vector<std::string> &names,const Columns &columns,double time)
{
   if(std::filesystem::exists(path)) throw std::runtime_error("existing history output");
   std::string variables;
   for(const auto &name:names) variables+=(variables.empty()?"":",")+name;
   void *file=nullptr;
   Tec(tecFileWriterOpen(path.c_str(),title,variables.c_str(),FILEFORMAT_SZL,FILETYPE_FULL,1,nullptr,&file),"open history");
   int32_t zone=0;
   Tec(tecZoneCreateIJK(file,title,columns.front().size(),1,1,nullptr,nullptr,nullptr,nullptr,0,0,0,&zone),"history zone");
   Tec(tecZoneSetUnsteadyOptions(file,zone,time,1),"history time");
   WriteColumns(file,zone,columns);
   Tec(tecFileWriterClose(&file),"close history");
   Tec(tecFileReaderOpen(path.c_str(),&file),"reopen history");
   CheckColumns(file,zone,columns,names.size(),time);
   Tec(tecFileReaderClose(&file),"close history reader");
}

inline std::vector<double> Gather(const std::vector<double> &local,MPI_Comm comm)
{
   int ranks=0,rank=0;
   MPI_Comm_size(comm,&ranks);
   MPI_Comm_rank(comm,&rank);
   int n=local.size();
   std::vector<int> counts(ranks),starts(ranks);
   MPI_Gather(&n,1,MPI_INT,counts.data(),1,MPI_INT,0,comm);
   for(int r=1;r<ranks;++r) starts[r]=starts[r-1]+counts[r-1];
   std::vector<double> combined(rank==0?starts.back()+counts.back():0);
   MPI_Gatherv(local.data(),n,MPI_DOUBLE,combined.data(),counts.data(),starts.data(),MPI_DOUBLE,0,comm);
   return combined;
}

inline void AppendFields(Columns &columns,int start,const Wide &u,const Physics &law)
{
   columns[start].push_back(u[0]);
   if(!law.euler) return;
   for(int c=1;c<4;++c) columns[start+c].push_back(u[c]);
   const auto p=Pressure(u,law.gamma);
   columns[start+4].push_back(u[1]/u[0]);
   columns[start+5].push_back(u[2]/u[0]);
   columns[start+6].push_back(p);
   columns[start+7].push_back(p/u[0]);
}

inline void WriteFinal(const std::filesystem::path &path,mfem::ParMesh &mesh,
                       const std::vector<Cell> &cells,const Field &state,const Physics &law,double time)
{
   const int dim=mesh.Dimension(),rank=mesh.GetMyRank(),fields=law.euler?8:1;
   const int nodal=dim+fields,nv=nodal+(dim==1?fields:0);
   std::string variables=dim==1?"X":"X,Y";
   variables+=law.euler?",Density,Momentum_X,Momentum_Y,Energy,Velocity_X,Velocity_Y,Pressure,P_over_rho":",U";
   if(dim==1)
      variables+=law.euler?",Density_mean,Momentum_X_mean,Momentum_Y_mean,Energy_mean,Velocity_X_from_mean,"
                           "Velocity_Y_from_mean,Pressure_from_mean,P_over_rho_from_mean":",U_mean";
   void *file=nullptr;
   if(rank==0)
   {
      if(std::filesystem::exists(path)) throw std::runtime_error("existing DG output");
      Tec(tecFileWriterOpen(path.c_str(),"DG solution",variables.c_str(),FILEFORMAT_SZL,FILETYPE_FULL,1,nullptr,&file),"open DG");
   }
   std::vector<Columns> sections;
   for(int32_t shape=(dim==1?0:1);shape<=(dim==1?0:2);++shape)
   {
      int32_t order=2,basis=0,zone=0;
      const auto nodes=output::CGNSNodes(shape,order);
      Columns columns(nv);
      for(int e=0;e<mesh.GetNE();++e)
      {
         const auto &fe=cells[e].element;
         if(output::CellShape(fe.GetGeomType())!=shape) continue;
         if(fe.GetOrder()!=order||fe.GetDof()!=int(nodes.size())) throw std::runtime_error("unsupported DG space");
         auto &map=*mesh.GetElementTransformation(e);
         mfem::Vector x(dim);
         for(std::size_t i=0;i<nodes.size();++i)
         {
            map.Transform(nodes[i],x);
            const auto &phi=cells[e].plot_shapes[i];
            for(int d=0;d<dim;++d) columns[d].push_back(x[d]);
            const auto u=EvaluateWide(state[e],phi);
            if(!law.Domain(u)) throw std::runtime_error("inadmissible DG plotting node");
            AppendFields(columns,dim,u,law);
         }
         if(dim==1) AppendFields(columns,nodal,Widen(cells[e].Mean(state[e])),law);
      }
      for(auto &column:columns) column=Gather(column,mesh.GetComm());
      if(rank!=0||columns.front().empty()) continue;
      const int64_t nn=columns.front().size(),ne=nn/int64_t(nodes.size());
      if(ne*int64_t(nodes.size())!=nn||nn>INT32_MAX) throw std::runtime_error("invalid DG node count");
      std::vector<int32_t> locations(nv,0),types(nv,1),connectivity(nn);
      std::fill_n(locations.begin(),nodal,1);
      const char *title=shape==0?"BAR2":shape==1?"TRI2":"QUAD2";
      Tec(tecZoneCreateFEMixed(file,title,nn,1,&shape,&order,&basis,&ne,types.data(),nullptr,locations.data(),
                               nullptr,0,0,0,&zone),"create native DG zone");
      Tec(tecZoneSetUnsteadyOptions(file,zone,time,1),"write time");
      if(dim==1)
      {
         output::LinePlotOrder sorted(nn,nodes.size(),[&](int i){return output::ToFloat(columns[0][i]);});
         connectivity=std::move(sorted.connectivity);
         for(int v=0;v<nv;++v)
         {
            const auto &indices=v<nodal?sorted.nodes:sorted.cells;
            auto original=columns[v];
            for(std::size_t i=0;i<indices.size();++i) columns[v][i]=original[indices[i]];
         }
      }
      else std::iota(connectivity.begin(),connectivity.end(),1);
      WriteColumns(file,zone,columns);
      Tec(tecZoneNodeMapWrite32(file,zone,0,1,nn,connectivity.data()),"write private node map");
      sections.push_back(std::move(columns));
   }
   if(rank==0)
   {
      Tec(tecFileWriterClose(&file),"close DG");
      Tec(tecFileReaderOpen(path.c_str(),&file),"reopen DG");
      for(std::size_t z=0;z<sections.size();++z) CheckColumns(file,z+1,sections[z],nodal,time);
      Tec(tecFileReaderClose(&file),"close DG reader");
   }
}

inline std::ofstream CSV(const std::filesystem::path &path)
{
   std::ofstream out(path);
   out.exceptions(std::ios::failbit|std::ios::badbit);
   out<<std::setprecision(17);
   return out;
}

class History
{
   const bool root;
   std::filesystem::path path;
   std::ofstream csv,steps,reject;
   std::vector<std::string> names;
   Columns columns;
   Budget initial{},preceding{},transport{};
   const std::size_t count;
   State conservation{},initial_state{};
   long double min_rho=INFINITY,min_p=INFINITY;
   Budget max_cell{-INFINITY,-INFINITY};
public:
   History(std::filesystem::path dir,std::size_t entropies)
      :root(mfem::Mpi::WorldRank()==0),path(std::move(dir)),count(entropies)
   {
      names={"Step","Time","dt"};
      for(std::size_t l=1;l<=count;++l)
         for(const auto *suffix:{"","_change_step","_change_initial","_boundary_step","_boundary_total","_balance"})
            names.push_back("H"+std::to_string(l)+suffix);
      columns.resize(names.size());
      if(!root) return;
      std::filesystem::create_directories(path);
      csv=CSV(path/"entropy.csv");
      for(std::size_t i=0;i<names.size();++i) csv<<(i?",":"")<<names[i];
      csv<<'\n';
      steps=CSV(path/"steps.csv");
      steps<<"step,time,dt,min_value,max_value,min_pressure,patch_excess_1,patch_excess_2,"
             "max_cell_excess_1,max_cell_excess_2,net_H1,net_H2,entropy_balance_H1,entropy_balance_H2,"
             "conservation_0,conservation_1,conservation_2,conservation_3,boundary_patch_excess\n";
      reject=CSV(path/"rejections.csv");
      reject<<"step,time,dt,trigger_family,reason,patch_excess_1,patch_excess_2\n";
   }
   void Rejection(int step,double time,double dt,const std::string &family,const Trial &trial)
   {
      if(root) reject<<step<<','<<time<<','<<dt<<','<<family<<','<<trial.rejection<<','
                     <<double(trial.patch_excess[0])<<','<<double(trial.patch_excess[1])<<std::endl;
   }
   double Record(int step,double time,double dt,const Physics &law,const Family &family,
               const std::vector<Cell> &cells,const Field &state,const Trial *trial,double inflow)
   {
      std::array<long double,6> sums{};
      long double min=INFINITY,max=-INFINITY,p=INFINITY;
      double local_rate=0;
      Budget max_excess=trial?trial->max_cell_excess:Budget{-INFINITY,-INFINITY};
      const int rank=mfem::Mpi::WorldRank();
      for(std::size_t e=0;e<cells.size();++e)
      {
         auto inspect=[&](const Wide &u)
         {
            min=std::min(min,u[0]);max=std::max(max,u[0]);
            if(law.euler) p=std::min(p,Pressure(u,law.gamma));
         };
         const auto &cell=cells[e];
         double speed=cell.nozzle?inflow:0;
         for(const auto &q:cell.data.points)
         {
            const auto u=EvaluateWide(state[e],q.shape);
            inspect(u);
            speed=std::max(speed,law.Speed(Narrow(u)));
            for(int c=0;c<4;++c) sums[c]+=q.weight*u[c];
            for(std::size_t l=0;l<count;++l) sums[4+l]+=q.weight*Eta(law,family.entropies[l],u);
         }
         local_rate=std::max(local_rate,speed*cell.cfl_scale);
         for(const auto &q:cell.own_faces) inspect(EvaluateWide(state[e],q.shape));
         for(const auto &shape:cell.plot_shapes) inspect(EvaluateWide(state[e],shape));
         if(!law.euler) cell.ScalarExtrema(state[e],[&](const mfem::Vector &s){inspect(EvaluateWide(state[e],s));});
      }
      MPI_Reduce(rank==0?MPI_IN_PLACE:sums.data(),sums.data(),6,MPI_LONG_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
      MPI_Reduce(rank==0?MPI_IN_PLACE:&min,&min,1,MPI_LONG_DOUBLE,MPI_MIN,0,MPI_COMM_WORLD);
      MPI_Reduce(rank==0?MPI_IN_PLACE:&max,&max,1,MPI_LONG_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
      MPI_Reduce(rank==0?MPI_IN_PLACE:&p,&p,1,MPI_LONG_DOUBLE,MPI_MIN,0,MPI_COMM_WORLD);
      MPI_Reduce(rank==0?MPI_IN_PLACE:max_excess.data(),max_excess.data(),2,MPI_LONG_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
      State net{};
      Budget eta_net{};
      if(trial)
      {
         MPI_Reduce(trial->boundary.data(),net.data(),4,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
         MPI_Reduce(trial->entropy_boundary.data(),eta_net.data(),2,MPI_LONG_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
      }
      if(!root) return local_rate;
      min_rho=std::min(min_rho,min);min_p=std::min(min_p,p);
      std::vector<double> row={double(step),time,dt};
      for(std::size_t l=0;l<count;++l)
      {
         const auto value=sums[4+l];
         if(!step) initial[l]=preceding[l]=value;
         transport[l]+=eta_net[l];
         row.insert(row.end(),{double(value),double(value-preceding[l]),double(value-initial[l]),
                               double(eta_net[l]),double(transport[l]),double(value-initial[l]+transport[l])});
         preceding[l]=value;
         max_cell[l]=std::max(max_cell[l],max_excess[l]);
      }
      for(std::size_t i=0;i<row.size();++i)
      {
         csv<<(i?",":"")<<row[i];
         columns[i].push_back(row[i]);
      }
      csv<<'\n';
      steps<<step<<','<<time<<','<<dt<<','<<double(min)<<','<<double(max)<<','<<double(p);
      for(std::size_t l=0;l<2;++l) steps<<','<<(trial&&l<count?double(trial->patch_excess[l]):0);
      for(std::size_t l=0;l<2;++l) steps<<','<<(trial&&l<count?double(max_excess[l]):0);
      for(auto value:transport) steps<<','<<double(value);
      for(std::size_t l=0;l<2;++l) steps<<','<<(l<count?double(preceding[l]-initial[l]+transport[l]):0);
      for(int c=0;c<4;++c)
      {
         conservation[c]+=net[c];
         if(!step) initial_state[c]=sums[c];
         steps<<','<<double(sums[c]-initial_state[c]+conservation[c]);
      }
      steps<<','<<(trial&&std::isfinite(trial->boundary_patch_excess)?double(trial->boundary_patch_excess):0)<<'\n';
      return local_rate;
   }
   void Finish(double time)
   {
      if(!root) return;
      csv.close();
      steps.close();
      reject.close();
      WriteSZL(path/"entropy.szplt","Total DG entropy vs time",names,columns,time);
      auto out=CSV(path/"diagnostics.csv");
      out<<"time,min_value,min_pressure,max_cell_excess_1,max_cell_excess_2\n"
         <<time<<','<<double(min_rho)<<','<<double(min_p)<<','<<double(max_cell[0])<<','
         <<(count==2?double(max_cell[1]):0)<<'\n';
   }
};
}
