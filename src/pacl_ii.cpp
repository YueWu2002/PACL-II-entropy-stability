#include "pp/pacl_output.hpp"
#include "pp/blast_wave.hpp"
#include "pp/riemann_reference.hpp"
#include <iostream>
#include "pp/wedge_boundary.hpp"
#include "pp/wedge_initial.hpp"

namespace
{
using namespace pp;
using namespace pp::pacl;
const double pi=std::acos(-1.0);
struct Run
{
   std::string example,geometry,dataset,method_name;
   int nx,ny;
   double end;
   std::filesystem::path output;
   Method method;
   Physics law;
   std::vector<Family> families;

   Run(char **args)
      :example(args[1]),geometry(args[2]),dataset(args[3]),method_name(args[4]),
       nx(std::stoi(args[5])),ny(std::stoi(args[6])),end(std::stod(args[7])),output(args[8]),
       method(method_name=="ssp"?Method::SSP:method_name=="ader"?Method::ADER:Method::LW),
       law(example!="transport"&&example!="buckley",example=="buckley",
           dataset=="up"?-3:dataset=="down"?-2:0,dataset=="up"?3:dataset=="down"?2:6,
           1.4)
   {
      if((method_name!="ssp"&&method_name!="ader"&&method_name!="lw")||
         nx<4||ny<1||!(end>0)||!std::isfinite(end))
         throw std::invalid_argument("invalid PACL-II method, resolution or duration");
      if(example=="transport"&&dataset=="j2")
         families={{"square_exp",{Entropy::Square,Entropy::Exponential}}};
      else if(example=="buckley"&&(dataset=="up"||dataset=="down"))
         families={{"square",{Entropy::Square}},{"phi",{Entropy::Phi}},
                   {"shifted_phi",{Entropy::ShiftedPhi}},{"pair",{Entropy::Phi,Entropy::ShiftedPhi}}};
      else if((example=="reflection"||example=="diffraction120"||example=="lax"||
               example=="blast"||example=="schardin134")&&dataset=="default")
         families={{"physical",{Entropy::Physical}}};
      else throw std::invalid_argument("invalid PACL-II example or dataset");
      if((LineMesh()&&(geometry!="line"||ny!=1))||
         (example=="diffraction120"&&(geometry!="mixed"||(nx!=1871&&nx!=119744)||ny!=1))||
         (example=="schardin134"&&(geometry!="mixed"||(nx!=321&&nx!=82176)||ny!=1))||
         (example=="reflection"&&(geometry!="quad"||nx!=4*ny))||
         (example=="buckley"&&nx%2))
         throw std::invalid_argument("invalid PACL-II mesh");
   }
   bool LineMesh() const
   { return example=="transport"||example=="buckley"||example=="lax"||example=="blast"; }
   bool Periodic() const
   { return example=="transport"; }
   double Left() const { return example=="buckley"?-0.5:0; }
   double Length() const { return example=="reflection"?4:1; }
   double LeftState() const { return dataset=="up"?-3:2; }
   double RightState() const { return dataset=="up"?3:-2; }
   State DiffractedPostShock() const { return Conservative1D({8,8.25,116.5},law.gamma); }
   State SchardinPostShock() const
   {
      constexpr double mach=1.34,gamma=1.4;
      const double ratio=(gamma+1)*mach*mach/((gamma-1)*mach*mach+2);
      return Conservative1D({1.4*ratio,mach*(1-1/ratio),1+2*gamma/(gamma+1)*(mach*mach-1)},gamma);
   }
   State Incident(bool behind) const
   {
      if(!behind) return Conservative1D({1.4,0,1},law.gamma);
      const double u=8.25*std::sqrt(3.)/2,v=-8.25/2;
      return {8,8*u,8*v,116.5/(law.gamma-1)+4*(u*u+v*v)};
   }
   State Exact(double x,double y,double time) const
   {
      if(example=="lax")
      {
         static const RiemannReference reference({0.445,0.698,3.528},{0.5,0,0.571},1.4);
         return Conservative1D(reference.Sample(x-0.5,time),law.gamma);
      }
      if(example=="blast") return BlastInitial(x);
      if(example=="transport")
      {
         const double v=1-std::cos(2*pi*(x-time));
         return {1+v*v,0,0,0};
      }
      if(example=="buckley") return {x<0?LeftState():RightState(),0,0,0};
      if(example=="schardin134") return WedgeInitialState(x,y,1,false,State{1.4,0,0,2.5},SchardinPostShock());
      if(example=="diffraction120") return WedgeInitialState(x,y,3.4,true,State{1.4,0,0,2.5},DiffractedPostShock());
      if(example=="reflection") return Incident(x<1./6+(y+20*time)/std::sqrt(3.));
      throw std::logic_error("missing initial condition");
   }
   std::optional<State> Exterior(const mfem::Vector &x,const Normal &n,double time,const State &interior) const
   {
      if(example=="lax") return Exact(n[0]<0?0:1,0,0);
      if(example=="blast") { auto wall=interior; wall[1]=-wall[1]; return wall; }
      if(example=="schardin134") return WedgeBoundary{3,1.5,true,SchardinPostShock()}(interior,x,n,time);
      if(example=="diffraction120") return WedgeBoundary{13,11,false,DiffractedPostShock()}(interior,x,n,time);
      if(example=="reflection")
      {
         if(n[0]<-0.5) return Incident(true);
         if(n[0]>0.5) return Incident(false);
         if(n[1]>0.5) return Exact(x[0],x[1],time);
         if(x[0]<1./6) return Incident(true);
         auto reflected=interior;
         reflected[2]=-reflected[2];
         return reflected;
      }
      if(example=="buckley") return State{n[0]<0?LeftState():RightState(),0,0,0};
      return std::nullopt;
   }
   mfem::Mesh Mesh() const
   {
      if(example=="schardin134") return mfem::Mesh("meshes/schardin134.msh",1,1);
      if(example=="diffraction120") return mfem::Mesh("meshes/diffraction120_r0.msh",1,1);
      const double height=1;
      auto base=LineMesh()?mfem::Mesh::MakeCartesian1D(nx,Length()):
         mfem::Mesh::MakeCartesian2D(nx,ny,geometry=="tri"?mfem::Element::TRIANGLE:
                                    mfem::Element::QUADRILATERAL,true,Length(),height);
      for(int v=0;v<base.GetNV();++v)
      {
         auto *x=base.GetVertex(v);
         x[0]+=Left();
      }
      if(!Periodic()) return base;
      const int d=base.Dimension();
      std::vector<mfem::Vector> shifts(d,mfem::Vector(d));
      for(int k=0;k<d;++k) {shifts[k]=0.;shifts[k][k]=k==0?Length():height;}
      return mfem::Mesh::MakePeriodic(base,base.CreatePeriodicVertexMapping(shifts));
   }
};

Field Initialize(const Run &run,const std::vector<Cell> &cells)
{
   Field state;
   for(const auto &cell:cells)
   {
      const int n=cell.data.mass.Height();
      auto initial=[&](const CellPoint &q)
      { return run.Exact(q.location[0],q.location.Size()>1?q.location[1]:0,0); };
      const auto anchor=initial(cell.data.points.front());
      Coefficients load(4*n,0);
      for(const auto &q:cell.data.points)
      {
         const auto u=initial(q);
         for(int c=0;c<4;++c)
            for(int j=0;j<n;++j) load[c*n+j]+=q.weight*q.shape[j]*(u[c]-anchor[c]);
      }
      auto projected=cell.Invert(load);
      for(int c=0;c<4;++c)
         for(int j=0;j<n;++j) projected[c*n+j]+=anchor[c];
      const auto mean=Widen(cell.Mean(projected));
      if(!run.law.Domain(mean)) throw std::runtime_error("initial mean is outside the domain");
      auto make=[&](double t)
      {
         auto u=projected;
         for(int c=0;c<4;++c)
            for(int j=0;j<n;++j) u[c*n+j]=double(mean[c]+t*(u[c*n+j]-mean[c]));
         return u;
      };
      auto feasible=[&](double t)
      {
         return cell.Bounded(run.law,make(t));
      };
      state.push_back(make(CheckedPhysical(1,feasible)));
   }
   return state;
}

double Envelope(const Run &run,double xi)
{
   // The lower (upper) flux envelope has the same minimum (maximum)
   // of f(u)-xi*u as f. Its derivative gives minus the Riemann state,
   // so a difference of envelope potentials integrates across shocks exactly.
   const bool increasing=run.dataset=="up";
   const double lower=run.law.lower,upper=run.law.upper;
   auto potential=[&](double u){return BuckleyFlux(u)-xi*u;};
   auto choose=[&](double a,double b){return increasing?std::min(a,b):std::max(a,b);};
   double value=choose(potential(lower),potential(upper));
   std::vector<double> cuts{lower,upper};
   for(int i=0;i<3;++i)
   {
      const double root=0.5+std::cos((std::acos(0.6)+2*i*pi)/3);
      if(root>lower&&root<upper) cuts.push_back(root);
   }
   std::sort(cuts.begin(),cuts.end());
   for(std::size_t i=1;i<cuts.size();++i)
   {
      double a=cuts[i-1],b=cuts[i];
      const bool rises=BuckleyDerivative(a)<BuckleyDerivative(b);
      if(xi<std::min(BuckleyDerivative(a),BuckleyDerivative(b))||
         xi>std::max(BuckleyDerivative(a),BuckleyDerivative(b))) continue;
      for(int j=0;j<55;++j)
      {
         const double mid=(a+b)/2;
         if((BuckleyDerivative(mid)<xi)==rises) a=mid; else b=mid;
      }
      value=choose(value,potential((a+b)/2));
   }
   return value;
}

void Errors(const Run &run,mfem::ParMesh &mesh,mfem::ParFiniteElementSpace &space,
            const std::vector<Cell> &cells,const Field &state,const std::filesystem::path &out)
{
   const bool profile=run.example=="buckley"||run.example=="lax"||run.example=="blast";
   if(!run.LineMesh()) return;
   const int dim=mesh.Dimension();
   const auto rule=VolumeRule(mfem::Geometry::SEGMENT,9);
   double norms[3]={};
   std::vector<double> local_profiles;
   for(int e=0;e<mesh.GetNE();++e)
   {
      auto &map=*mesh.GetElementTransformation(e);
      const auto &fe=*space.GetFE(e);
      mfem::Vector shape(fe.GetDof()),x(dim);
      const bool tri=fe.GetGeomType()==mfem::Geometry::TRIANGLE;
      const auto numerical=cells[e].Mean(state[e]);
      double avg_ref=0;
      auto sample=[&](double i,double j,double weight)
      {
         mfem::IntegrationPoint ip;
         ip.Set2(i,tri?(1-i)*j:j);
         map.SetIntPoint(&ip);
         map.Transform(ip,x);
         fe.CalcShape(ip,shape);
         const double error=std::abs(double(EvaluateWide(state[e],shape)[0])-run.Exact(x[0],dim==2?x[1]:0,run.end)[0]);
         const double w=weight*map.Weight()*(tri?1-i:1);
         norms[0]+=w*error;norms[1]+=w*error*error;
         avg_ref+=w*run.Exact(x[0],dim==2?x[1]:0,run.end)[0]/cells[e].data.volume;
      };
      if(run.example!="buckley"&&run.example!="blast"&&run.example!="lax")
         for(int i=0;i<rule.GetNPoints();++i)
            for(int j=0;j<(dim==1?1:rule.GetNPoints());++j)
               sample(rule.IntPoint(i).x,dim==1?0:rule.IntPoint(j).x,rule.IntPoint(i).weight*
                      (dim==1?1:rule.IntPoint(j).weight));
      if(profile)
      {
         mfem::IntegrationPoint edge;
         edge.Set1(0.0);map.Transform(edge,x);
         const double l=x[0];
         edge.Set1(1);map.Transform(edge,x);
         const double r=x[0];
         const double midpoint=(l+r)/2;
         if(run.example=="buckley")
         {
            avg_ref=run.end*(Envelope(run,l/run.end)-Envelope(run,r/run.end))/(r-l);
            norms[0]+=(r-l)*std::abs(numerical[0]-avg_ref);
         }
         if(run.example=="lax")
         {
            // For a self-similar density, (xi*rho - momentum)' = rho, also across shocks.
            auto primitive=[&](double x)
            {
               const auto u=run.Exact(x,0,run.end);
               return (x-0.5)*u[0]-run.end*u[1];
            };
            avg_ref=(primitive(r)-primitive(l))/(r-l);
            norms[0]+=(r-l)*std::abs(numerical[0]-avg_ref);
         }
         const auto exact=run.Exact(midpoint,0,run.end);
         local_profiles.insert(local_profiles.end(),{midpoint,l,r,numerical[0],avg_ref,
                              numerical[1],numerical[3],double(run.law.euler?Pressure(Widen(numerical),run.law.gamma):0),
                              run.law.euler?exact[1]:0,run.law.euler?exact[3]:0,
                              double(run.law.euler?Pressure(Widen(exact),run.law.gamma):0)});
      }
      else
      {
         const int samples=dim==1?100:24;
         for(int i=0;i<=samples;++i)
            for(int j=0;j<=(dim==1?0:samples);++j)
            {
               mfem::IntegrationPoint ip;
               const double xx=double(i)/samples,yy=double(j)/samples;
               ip.Set2(xx,tri?(1-xx)*yy:yy);
               map.Transform(ip,x);
               fe.CalcShape(ip,shape);
               const double error=std::abs(double(EvaluateWide(state[e],shape)[0])-run.Exact(x[0],dim==2?x[1]:0,run.end)[0]);
               norms[2]=std::max(norms[2],error);
            }
      }
      map.SetIntPoint(nullptr);
   }
   MPI_Allreduce(MPI_IN_PLACE,norms,2,MPI_DOUBLE,MPI_SUM,mesh.GetComm());
   MPI_Allreduce(MPI_IN_PLACE,norms+2,1,MPI_DOUBLE,MPI_MAX,mesh.GetComm());
   if(profile)
   {
      const auto values=Gather(local_profiles,mesh.GetComm());
      if(mfem::Mpi::WorldRank()==0)
      {
         auto csv=CSV(out/"profile.csv");
         const int stride=11,cols=run.example=="blast"?4:run.law.euler?stride:5;
         csv<<"x,x_left,x_right,numerical_mean";
         if(run.example!="blast") csv<<",reference_mean";
         if(run.law.euler&&run.example!="blast") csv<<",momentum_mean,energy_mean,pressure_from_mean,reference_midpoint_momentum,"
                                  "reference_midpoint_energy,reference_midpoint_pressure";
         csv<<'\n';
         std::vector<std::size_t> ordered(values.size()/stride);
         std::iota(ordered.begin(),ordered.end(),0);
         std::sort(ordered.begin(),ordered.end(),[&](auto a,auto b){return values[stride*a]<values[stride*b];});
         for(auto row:ordered)
         {
            for(int j=0;j<cols;++j) csv<<(j?",":"")<<values[stride*row+j];
            csv<<'\n';
         }
      }
   }
   if(mfem::Mpi::WorldRank()==0)
   {
      if(run.example=="blast") return;
      auto file=CSV(out/"errors.csv");
      if(run.example=="buckley"||run.example=="lax") file<<"L1_mean\n"<<norms[0]<<'\n';
      else file<<"L1,L2,Linf_sampled\n"<<norms[0]<<','<<std::sqrt(norms[1])<<','<<norms[2]<<'\n';
   }
}
}

int main(int argc,char **argv)
{
   mfem::Mpi::Init(argc,argv);
   mfem::Hypre::Init();
   const int rank=mfem::Mpi::WorldRank();
   try
   {
      if(argc!=9) throw std::invalid_argument("usage: pacl_ii example mesh data method Nx Ny T fresh_output_directory");
      const Run run(argv);
      if(rank==0)
      {
         if(std::filesystem::exists(run.output))
            throw std::runtime_error("output directory already exists");
         std::filesystem::create_directories(run.output);
         auto config=CSV(run.output/"configuration.csv");
         config<<"example,geometry,dataset,method,nx,ny,end,ranks,degree,volume_edge_gauss,triangle_exactness,time_rule,conservative_time_points,entropy_time_points,"
                 "picard,root,oe,entropy_tolerance,floor,limiter,bound_enforcement,enabled_entropy_families\n"
               <<run.example<<','<<run.geometry<<','<<run.dataset<<','<<run.method_name<<','<<run.nx<<','<<run.ny<<','
               <<run.end<<','<<mfem::Mpi::WorldSize()<<",2,3,4,"<<(run.method==Method::SSP?"Heun_stages_entropy_left_Radau,3,3":"left_Radau")
               <<(run.method==Method::ADER?",2,3":run.method==Method::LW?",3,3":"")<<','<<(run.method==Method::ADER?2:0)<<','
               <<CFLRoot(run.method)<<",0,1e-11,"<<pp::pacl::floor<<",endpoint_secant,"
               <<(run.law.euler?"volume_faces_and_tecplot":"whole_P2")<<',';
         for(const auto &family:run.families) config<<family.name<<' ';
         config<<'\n';
      }
      MPI_Barrier(MPI_COMM_WORLD);
      auto serial=run.Mesh();
      mfem::ParMesh mesh(MPI_COMM_WORLD,serial);
      if(run.example=="diffraction120"&&run.nx==119744)
         for(int level=0;level<3;++level) mesh.UniformRefinement();
      if(run.example=="schardin134")
      {
         if(mesh.GetGlobalNE()!=321) throw std::runtime_error("Schardin coarse mesh count mismatch");
         if(run.nx==82176) for(int level=0;level<4;++level) mesh.UniformRefinement();
         if(mesh.GetGlobalNE()!=run.nx) throw std::runtime_error("Schardin refined mesh count mismatch");
      }
      const auto global_cells=mesh.GetGlobalNE();
      if(run.example=="diffraction120"&&global_cells!=run.nx) throw std::runtime_error("diffraction mesh count mismatch");
      mfem::DG_FECollection fec(2,mesh.Dimension());
      mfem::ParFiniteElementSpace space(&mesh,&fec);
      ReferenceHessians reference;
      auto *cache=run.method==Method::LW?&reference:nullptr;
      std::vector<Cell> cells;
      cells.reserve(mesh.GetNE());
      for(int e=0;e<mesh.GetNE();++e) cells.emplace_back(mesh,e,*space.GetFE(e),cache);
      auto faces=MakeFaces(mesh,space,cells,false,cache);
      auto initial=Initialize(run,cells);
      std::vector<Field> states(run.families.size(),initial);
      std::vector<History> histories;
      const double inflow=0;
      std::vector<double> rates(run.families.size());
      const double cfl=CFLRoot(run.method);
      const bool transport=run.example=="transport";
      for(std::size_t k=0;k<run.families.size();++k)
      {
         const auto &family=run.families[k];
         histories.emplace_back(run.output/family.name,family.entropies.size());
         rates[k]=histories.back().Record(0,0,0,run.law,family,cells,states[k],nullptr,inflow);
      }
      long double transport_min=INFINITY,transport_max=-INFINITY;
      auto track_transport=[&]()
      {
         for(std::size_t e=0;e<cells.size();++e)
            cells[e].ScalarExtrema(states[0][e],[&](const mfem::Vector &shape)
            {
               const auto value=EvaluateWide(states[0][e],shape)[0];
               transport_min=std::min(transport_min,value);
               transport_max=std::max(transport_max,value);
            });
      };
      if(transport) track_transport();
      Stepper stepper(mesh,fec,run.law,cells,faces,[&](const auto &x,const auto &n,double t,const State &u){return run.Exterior(x,n,t,u);},run.method);
      std::ofstream progress,retry;
      if(rank==0)
      {
         progress=CSV(run.output/"progress.csv");
         progress<<"step,time,dt,rejections,trigger_family\n";
         retry=CSV(run.output/"rejections.csv");
         retry<<"step,time,dt,trigger_family,reason,patch_excess_1,patch_excess_2\n";
      }

      auto save_field=[&](const Field &state,const std::string &prefix,double time)
      {
         // Keep the solver coefficients at their original precision independently of Tecplot.
         if(run.law.euler)
         {
            auto boundary=[&](const State &u,const mfem::Vector &x,const Normal &n,double t)
            { return run.Exterior(x,n,t,u).value_or(u); };
            const auto gradient=output::DensityGradient(mesh,space,state,time,run.law.gamma,boundary);
            output::SaveCheckpoint(prefix,mesh,space,state,gradient,time,true,run.law.gamma,pp::pacl::floor);
         }
         else
         {
            Field scalar=state;
            for(int e=0;e<mesh.GetNE();++e) scalar[e].resize(space.GetFE(e)->GetDof());
            output::SaveCheckpoint(prefix,mesh,space,scalar,{},time,false,0,0);
         }
         WriteFinal(prefix+".szplt",mesh,cells,state,run.law,time);
      };
      double time=0;
      int step=0;
      while(time<run.end)
      {
         double target=run.end;
         if(run.example=="schardin134")
            for(double snapshot:{0.521,1.104})
               if(time<snapshot) target=std::min(target,snapshot);
         const double remaining=target-time;
         double dt=remaining;
         double rate=*std::max_element(rates.begin(),rates.end());
         MPI_Allreduce(MPI_IN_PLACE,&rate,1,MPI_DOUBLE,MPI_MAX,mesh.GetComm());
         if(rate>0) dt=std::min(dt,cfl/rate);
         std::vector<Trial> trials;
         int rejects=0;
         std::string trigger;
         for(;;)
         {
            if(!(dt>0)||time+dt==time||rejects>=48)
               throw std::runtime_error("time-step retries exhausted");
            trials.clear();
            for(std::size_t k=0;k<states.size();++k)
            {
               trials.push_back(stepper.Advance(states[k],run.families[k],dt,time));
               if(!trials.back().rejection.empty())
               {
                  trigger=run.families[k].name;
                  if(rank==0)
                     retry<<step+1<<','<<time<<','<<dt<<','<<trigger<<','<<trials.back().rejection<<','
                          <<double(trials.back().patch_excess[0])<<','<<double(trials.back().patch_excess[1])<<std::endl;
                  for(auto &record:histories) record.Rejection(step+1,time,dt,trigger,trials.back());
                  break;
               }
            }
            if(trials.size()==states.size()&&trials.back().rejection.empty()) break;
            ++rejects;
            dt/=2;
         }
         time=dt==remaining?target:time+dt;
         ++step;
         for(std::size_t k=0;k<states.size();++k)
         {
            states[k]=std::move(trials[k].state);
            rates[k]=histories[k].Record(step,time,dt,run.law,run.families[k],cells,states[k],&trials[k],inflow);
         }
         if(run.example=="schardin134"&&time==target&&time<run.end)
         {
            const auto prefix=run.output/"physical"/(time==0.521?"snapshot_T0.521":"snapshot_T1.104");
            save_field(states.front(),prefix.string(),time);
         }
         if(transport) track_transport();
         if(rank==0) progress<<step<<','<<time<<','<<dt<<','<<rejects<<','<<trigger<<std::endl;
      }
      for(std::size_t k=0;k<states.size();++k)
      {
         const auto out=run.output/run.families[k].name;
         Errors(run,mesh,space,cells,states[k],out);
         save_field(states[k],(out/"final").string(),time);
         histories[k].Finish(time);
      }
      if(transport)
      {
         MPI_Allreduce(MPI_IN_PLACE,&transport_min,1,MPI_LONG_DOUBLE,MPI_MIN,MPI_COMM_WORLD);
         MPI_Allreduce(MPI_IN_PLACE,&transport_max,1,MPI_LONG_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
         if(rank==0)
         {
            auto bounds=CSV(run.output/"polynomial_bounds.csv");
            bounds<<"states_checked,min_value,max_value\n"<<step+1<<','<<std::setprecision(21)
                  <<transport_min<<','<<transport_max<<'\n';
         }
      }
      if(rank==0)
      {
         auto summary=CSV(run.output/"success.csv");
         summary<<"time,steps,cells\n"<<time<<','<<step<<','<<global_cells<<'\n';
      }
   }
   catch(const std::exception &e)
   {
      std::cerr<<"rank "<<rank<<": "<<e.what()<<std::endl;
      MPI_Abort(MPI_COMM_WORLD,1);
      return 1;
   }
}
