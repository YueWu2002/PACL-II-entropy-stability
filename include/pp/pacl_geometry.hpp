#pragma once
#include "pp/pacl_physics.hpp"
#include "pp/tecplot_nodes.hpp"
#include "pp/face_exchange.hpp"
#include "pp/scalar_spatial.hpp"
#include <memory>
#include <map>
#include <tuple>

namespace pp::pacl
{
inline Wide EvaluateWide(const Coefficients &u,const mfem::Vector &shape)
{
   const int n=shape.Size();
   Wide value{};
   for(int c=0;c<4;++c)
   {
      const long double base=u[c*n];
      value[c]=base;
      for(int i=1;i<n;++i) value[c]+=shape[i]*(u[c*n+i]-base);
   }
   return value;
}
inline State Narrow(const Wide &u)
{ return {double(u[0]),double(u[1]),double(u[2]),double(u[3])}; }

// Owned by one solver run. The finite elements outlive the cache.
class ReferenceHessians
{
   using Matrices=std::array<mfem::DenseMatrix,2>;
   using Point=std::pair<double,double>;
   std::map<const mfem::FiniteElement *,std::map<Point,Matrices>> entries;
public:
   const Matrices &Get(const mfem::FiniteElement &fe,const mfem::IntegrationPoint &ip)
   {
      const int dim=fe.GetDim(),nd=fe.GetDof(),p=fe.GetOrder();
      auto &points=entries[&fe];
      auto [it,fresh]=points.try_emplace(Point{ip.x,dim==2?ip.y:0});
      auto &h=it->second;
      if(!fresh) return h;
      // Along a coordinate line every reference first derivative is a
      // polynomial of degree at most p. Differentiate its interpolant.
      const auto type=mfem::BasisType::GaussLegendre;
      auto &basis=mfem::poly1d.GetBasis(p,type);
      const auto nodes=mfem::poly1d.GetPoints(p,type);
      mfem::Vector weights(p+1),derivatives(p+1);
      mfem::DenseMatrix shape_gradient(nd,dim);
      for(int j=0;j<dim;++j)
      {
         h[j].SetSize(nd,dim);
         h[j]=0.;
         basis.Eval(j==0?ip.x:ip.y,weights,derivatives);
         for(int l=0;l<=p;++l)
         {
            auto sample=ip;
            (j==0?sample.x:sample.y)=nodes[l];
            fe.CalcDShape(sample,shape_gradient);
            h[j].Add(derivatives[l],shape_gradient);
         }
      }
      return h;
   }
};

struct Trace
{
   mfem::Vector shape;
   mfem::DenseMatrix gradient;
   std::array<mfem::DenseMatrix,2> hessian;
   std::vector<double> hats;
   Trace(const mfem::FiniteElement &fe,mfem::ElementTransformation &map,
         const mfem::IntegrationPoint &point,ReferenceHessians *cache)
   {
      const int nd=fe.GetDof(),dim=fe.GetDim();
      shape.SetSize(nd);
      fe.CalcShape(point,shape);
      hats=VertexHats(fe.GetGeomType(),point);
      if(!cache) return;
      map.SetIntPoint(&point);
      gradient.SetSize(nd,dim);
      fe.CalcPhysDShape(map,gradient);
      mfem::DenseMatrix inverse(map.InverseJacobian());
      const auto &reference=cache->Get(fe,point);
      const auto &iso=dynamic_cast<const mfem::IsoparametricTransformation &>(map);
      const auto &coordinates=iso.GetPointMat();
      const auto &geometry=cache->Get(*iso.GetFE(),point);
      for(int a=0;a<dim;++a)
      {
         hessian[a].SetSize(nd,dim);
         hessian[a]=0.;
      }
      for(int j=0;j<dim;++j)
         for(int k=0;k<dim;++k)
         {
            Normal curvature{};
            for(int d=0;d<dim;++d)
               for(int l=1;l<coordinates.Width();++l)
                  curvature[d]+=(coordinates(d,l)-coordinates(d,0))*geometry[j](l,k);
            for(int i=0;i<nd;++i)
            {
               double corrected=reference[j](i,k);
               for(int d=0;d<dim;++d) corrected-=gradient(i,d)*curvature[d];
               for(int a=0;a<dim;++a)
                  for(int b=0;b<dim;++b)
                     hessian[a](i,b)+=corrected*inverse(k,a)*inverse(j,b);
            }
         }
      map.SetIntPoint(nullptr);
   }
   TaylorState Taylor(const Physics &law,const Coefficients &u) const
   {
      const int n=shape.Size(),dim=gradient.Width();
      std::array<State,2> grad{};
      std::array<std::array<State,2>,2> hess{};
      for(int c=0;c<4;++c)
         for(int i=1;i<n;++i)
         {
            const double difference=u[c*n+i]-u[c*n];
            for(int a=0;a<dim;++a)
            {
               grad[a][c]+=difference*gradient(i,a);
               for(int b=0;b<dim;++b) hess[a][b][c]+=difference*hessian[a](i,b);
            }
         }
      return CK(law,Narrow(EvaluateWide(u,shape)),grad,hess,dim);
   }
};

inline std::vector<mfem::Vector> HatGradients(mfem::Geometry::Type geom,
                  mfem::ElementTransformation &map,const mfem::IntegrationPoint &p)
{
   std::vector<Normal> ref;
   if(geom==mfem::Geometry::SEGMENT) ref={{-1,0},{1,0}};
   else if(geom==mfem::Geometry::TRIANGLE) ref={{-1,-1},{1,0},{0,1}};
   else ref={{p.y-1,p.x-1},{1-p.y,-p.x},{p.y,p.x},{-p.y,1-p.x}};
   map.SetIntPoint(&p);
   const auto &inverse=map.InverseJacobian();
   std::vector<mfem::Vector> out(ref.size(),mfem::Vector(inverse.Width()));
   for(std::size_t a=0;a<ref.size();++a)
      for(int d=0;d<inverse.Width();++d)
      {
         out[a][d]=0;
         for(int i=0;i<inverse.Height();++i) out[a][d]+=ref[a][i]*inverse(i,d);
      }
   map.SetIntPoint(nullptr);
   return out;
}

inline double Largest(mfem::DenseMatrix &a,mfem::DenseMatrix &b)
{
   mfem::DenseMatrixGeneralizedEigensystem eigen(a,b);
   eigen.Eval();
   double largest=0;
   for(int i=0;i<a.Height();++i)
   {
      const auto real=eigen.EigenvalueRealPart(i),imag=eigen.EigenvalueImagPart(i);
      if(!std::isfinite(real)||!std::isfinite(imag)||std::abs(imag)>1e-9*std::max(1.,std::abs(real)))
         throw std::runtime_error("invalid CFL eigenproblem");
      largest=std::max(largest,real);
   }
   return largest;
}

struct Cell
{
   const mfem::FiniteElement &element;
   CellData data;
   mfem::DenseMatrix inverse_mass;
   mfem::Array<int> vertices;
   std::vector<Trace> volume;
   std::vector<mfem::Vector> plot_shapes;
   std::vector<std::vector<mfem::Vector>> hat_gradient;
   std::vector<FacePoint> own_faces;
   double cfl_scale=0;
   bool nozzle=false;

   Cell(mfem::ParMesh &mesh,int e,const mfem::FiniteElement &fe,ReferenceHessians *cache)
      :element(fe),data(fe,*mesh.GetElementTransformation(e),fe.GetOrder()),inverse_mass(fe.GetDof())
   {
      auto &map=*mesh.GetElementTransformation(e);
      for(const auto &ip:output::CGNSNodes(output::CellShape(fe.GetGeomType()),fe.GetOrder()))
      {
         plot_shapes.emplace_back(fe.GetDof());
         fe.CalcShape(ip,plot_shapes.back());
      }
      mesh.GetElementVertices(e,vertices);
      mfem::DenseMatrixInverse inverse(data.mass);
      inverse.GetInverseMatrix(inverse_mass);
      for(const auto &q:data.points)
      {
         volume.emplace_back(fe,map,q.reference,cache);
         hat_gradient.push_back(HatGradients(fe.GetGeomType(),map,q.reference));
      }
      const int n=fe.GetDof(),dim=fe.GetDim();
      for(int a=0;a<vertices.Size();++a)
      {
         mfem::DenseMatrix omega(n),hat(n);
         omega=0.0;hat=0.0;
         std::array<mfem::DenseMatrix,2> derivative{mfem::DenseMatrix(n),mfem::DenseMatrix(n)};
         for(auto &matrix:derivative) matrix=0.0;
         for(std::size_t q=0;q<data.points.size();++q)
         {
            const auto &p=data.points[q];
            const double w=p.weight*hat_gradient[q][a].Norml2();
            for(int i=0;i<n;++i)
               for(int j=0;j<n;++j)
               {
                  omega(i,j)+=w*p.shape[i]*p.shape[j];
                  hat(i,j)+=p.weight*p.hats[a]*p.shape[i]*p.shape[j];
                  for(int d=0;d<dim;++d) derivative[d](i,j)+=w*p.gradient(i,d)*p.gradient(j,d);
               }
         }
         double norm2=0;
         for(int d=0;d<dim;++d) norm2+=Largest(derivative[d],omega);
         cfl_scale=std::max({cfl_scale,Largest(omega,hat),std::sqrt(norm2)});
      }
   }
   template <typename Inspect>
   void ScalarExtrema(const Coefficients &u,Inspect inspect) const
   {
      InspectP2Extrema(element,[&](const mfem::Vector &s){return EvaluateWide(u,s)[0];},inspect);
   }

   bool Bounded(const Physics &law,const Coefficients &u) const
   {
      for(const auto &q:volume) if(!law.Domain(EvaluateWide(u,q.shape))) return false;
      for(const auto &f:own_faces) if(!law.Domain(EvaluateWide(u,f.shape))) return false;
      for(const auto &shape:plot_shapes) if(!law.Domain(EvaluateWide(u,shape))) return false;
      bool ok=true;
      if(!law.euler) ScalarExtrema(u,[&](const mfem::Vector &s){ok&=law.Domain(EvaluateWide(u,s));});
      return ok;
   }

   Coefficients Invert(const Coefficients &load) const
   {
      const int n=data.mass.Height();
      Coefficients result(4*n,0);
      for(int c=0;c<4;++c)
         for(int i=0;i<n;++i)
            for(int j=0;j<n;++j)
               result[c*n+i]+=inverse_mass(i,j)*load[c*n+j];
      CheckResidual(result,load.size());
      return result;
   }
   State Anchor(const Coefficients &u) const
   {
      const int n=data.mass.Height();
      return {u[0],u[n],u[2*n],u[3*n]};
   }
   State Mean(const Coefficients &u,int vertex=-1) const
   {
      const auto anchor=Anchor(u);
      Wide mean=Widen(anchor);
      const int n=data.mass.Height();
      const double mass=vertex<0?data.volume:data.hat_masses[vertex];
      for(int c=0;c<4;++c)
         for(int j=1;j<n;++j)
            mean[c]+=((long double)u[c*n+j]-anchor[c])*
               (vertex<0?data.mean_moments[j]:data.hat_moments(vertex,j))/mass;
      return Narrow(mean);
   }
};

struct Face
{
   int left,right,ghost;
   double weight;
   Normal normal;
   mfem::Vector location;
   Trace minus;
   std::unique_ptr<Trace> plus;
};

inline std::vector<Face> MakeFaces(mfem::ParMesh &mesh,mfem::ParFiniteElementSpace &space,
                                  std::vector<Cell> &cells,bool jet,ReferenceHessians *cache)
{
   std::vector<Face> faces;
   const int dim=mesh.Dimension();
   const auto line=VolumeRule(mfem::Geometry::SEGMENT,2);
   auto append=[&](mfem::FaceElementTransformations &tr,bool shared)
   {
      const int left=tr.Elem1No,right=shared?-1:tr.Elem2No;
      const int ghost=shared?tr.Elem2No-mesh.GetNE():-1;
      std::vector<double> cuts{0,1};
      bool nozzle=false;
      if(jet&&right<0&&!shared)
      {
         mfem::Vector a(2),b(2);
         mfem::IntegrationPoint end;
         end.Set1(0.0);tr.Transform(end,a);
         end.Set1(1);tr.Transform(end,b);
         if(std::abs(a[0])<1e-12&&std::abs(b[0])<1e-12)
         {
            for(double y:{-0.05,0.05})
            {
               const double cut=(y-a[1])/(b[1]-a[1]);
               if(cut>0&&cut<1) cuts.push_back(cut);
            }
            std::sort(cuts.begin(),cuts.end());
            nozzle=std::min(a[1],b[1])<0.05&&std::max(a[1],b[1])>-0.05;
            cells[left].nozzle|=nozzle;
         }
      }
      for(std::size_t k=1;k<cuts.size();++k)
         for(int q=0;q<(dim==1?1:line.GetNPoints());++q)
         {
            mfem::IntegrationPoint ip;
            const double fraction=cuts[k]-cuts[k-1];
            ip.Set1(dim==1?0:cuts[k-1]+fraction*line.IntPoint(q).x);
            tr.SetAllIntPoints(&ip);
            const auto left_point=tr.GetElement1IntPoint();
            Normal normal={left_point.x<0.5?-1.:1.,0};
            double weight=1;
            if(dim==2)
            {
               mfem::Vector n(2); mfem::CalcOrtho(tr.Jacobian(),n);
               const auto length=n.Norml2();
               weight=length*fraction*line.IntPoint(q).weight;
               normal={n[0]/length,n[1]/length};
            }
            mfem::Vector location(dim);tr.Transform(ip,location);
            auto plus=std::unique_ptr<Trace>();
            if(right>=0||shared)
            {
               const auto &fe=shared?*space.GetFaceNbrFE(ghost):*space.GetFE(right);
               plus=std::make_unique<Trace>(fe,*tr.Elem2,tr.GetElement2IntPoint(),cache);
            }
            Trace minus(*space.GetFE(left),*tr.Elem1,left_point,cache);
            cells[left].own_faces.push_back({weight,normal,minus.shape});
            if(right>=0) cells[right].own_faces.push_back({weight,{-normal[0],-normal[1]},plus->shape});
            faces.push_back({left,right,ghost,weight,normal,std::move(location),std::move(minus),std::move(plus)});
         }
   };
   mesh.ExchangeFaceNbrData();
   for(int f=0;f<mesh.GetNumFaces();++f)
      if(!mesh.GetFaceInformation(f).IsShared())
         if(auto *tr=mesh.GetFaceElementTransformations(f)) append(*tr,false);
   for(int f=0;f<mesh.GetNSharedFaces();++f) append(*mesh.GetSharedFaceTransformations(f),true);
   return faces;
}
}
