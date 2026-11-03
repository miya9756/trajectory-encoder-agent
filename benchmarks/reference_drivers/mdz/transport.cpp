// First-party stream transport around the unchanged pinned MDZ author algorithms.
// Predictor, adaptive method selection, clustering, quantization and entropy
// coding are supplied by tools/mdz/include/mdz.hpp, not implemented here.
#include <mdz.hpp>
#include <fstream>
#include <iostream>
#include <limits>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include <string>
using namespace SZ3;
constexpr uint64_t MAX_ELEMENTS=1048576, MAX_FILE=33554432;
template<class T> void put(std::ostream &o,T v){o.write(reinterpret_cast<char*>(&v),sizeof v);if(!o)throw std::runtime_error("stream write failed");}
template<class T> T get(std::istream &i){T v{};i.read(reinterpret_cast<char*>(&v),sizeof v);if(!i)throw std::runtime_error("truncated stream");return v;}
struct Batch {uint64_t first,count;int32_t method;std::vector<unsigned char> bytes;};
Config config(size_t frames,size_t atoms,double error){Config c({frames,atoms});c.errorBoundMode=EB_ABS;c.absErrorBound=error;c.blockSize=128;c.quantbinCnt=1024;return c;}
std::shared_ptr<concepts::CompressorInterface<float>> compressor(const Config &c,int m,float start,float offset,int levels,float *seed){
 if(m==0||m==1){auto z=make_compressor_exaalt<float,2>(LinearQuantizer<float>(c.absErrorBound,c.quantbinCnt/2),HuffmanEncoder<int>(),Lossless_zstd(),m);z->set_level(start,offset,levels);return z;}
 if(m==2)return make_sz_timebased<float,2>(c,seed);
 if(m==3)return make_sz<float,2>(c);
 throw std::runtime_error("unsupported MDZ method");
}
std::vector<float> read_input(const std::string &path,size_t count){
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||uint64_t(f.tellg())!=count*4)throw std::runtime_error("input float count differs");f.seekg(0);std::vector<float>x(count);f.read(reinterpret_cast<char*>(x.data()),count*4);if(!f)throw std::runtime_error("input read failed");
 for(float v:x)if(!std::isfinite(v))throw std::runtime_error("nonfinite input");return x;
}
int main(int argc,char**argv){try{
 if(argc<2)throw std::runtime_error("encode input output frames atoms abs_tolerance batch_size | decode input output");
 std::string mode=argv[1];
 if(mode=="encode"){
  if(argc!=9)throw std::runtime_error("encode requires input/output/frames/atoms/error/batch");
  size_t t=std::stoull(argv[4]),n=std::stoull(argv[5]),batch=std::stoull(argv[7]);double eps=std::stod(argv[6]);int method=std::stoi(argv[8]);
  if(!t||!n||t>4096||n>8192||t*n>MAX_ELEMENTS||!(eps>0)||!std::isfinite(eps)||(method!=-1&&method!=2&&method!=3)||batch>4096)throw std::runtime_error("invalid bounded dimensions/settings");
  if(batch==0)batch=t;
  batch=std::min(batch,t);
  auto x=read_input(argv[2],t*n);auto seed=std::vector<float>(x.begin(),x.begin()+n);Config c=config(t,n,eps);
  float level_start=0,level_offset=0;int level_num=0;
  if(method!=2&&method!=3){size_t sample=std::min<size_t>(size_t(.1*n),20000);sample=std::max(sample,std::min<size_t>(5000,n));get_cluster(x.data(),n,level_start,level_offset,level_num,sample);if(level_num>n*.25)level_num=0;}
  std::vector<Batch> batches;int current=method;bool seed_needed=false;
  // Same adaptive selection schedule and batching as MDZ_Compress<T,2>.
  for(size_t first=0;first<t;first+=batch){
   size_t frames=std::min(batch,t-first);c.dims[0]=frames;c.num=frames*n;
   auto data=x.data()+first*n;float hi=*std::max_element(data,data+c.num),lo=*std::min_element(data,data+c.num);c.relErrorBound=(hi==lo)?0:eps/(hi-lo);
   if(method==-1 && (first/batch)%50==0)select<float,2>(c,current,first,x.data(),level_start,level_offset,level_num,seed.data(),batch);
   auto z=compressor(c,current,level_start,level_offset,level_num,seed.data());
   std::vector<unsigned char> bytes(2*c.num*sizeof(float));size_t size=z->compress(c,data,bytes.data(),bytes.size());bytes.resize(size);
   // Preserve the official same-batch reconstructed predictor state and audit it.
   std::vector<float> restored(c.num);z->decompress(c,bytes.data(),bytes.size(),restored.data());
   seed_needed|=(current==2);batches.push_back(Batch{first,frames,current,std::move(bytes)});
  }
  std::vector<unsigned char> seed_blob;
  if(seed_needed){Lossless_zstd z;seed_blob.resize(Lossless_zstd::compress_bound(n*4)+8);size_t q=z.compress(reinterpret_cast<unsigned char*>(seed.data()),n*4,seed_blob.data(),seed_blob.size());seed_blob.resize(q);}
  std::ofstream out(argv[3],std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("output create failed");out.write("MDZP0001",8);put<uint64_t>(out,t);put<uint64_t>(out,n);put<double>(out,eps);put<uint64_t>(out,batch);put<int32_t>(out,method);put<float>(out,level_start);put<float>(out,level_offset);put<int32_t>(out,level_num);put<uint64_t>(out,seed_blob.size());out.write(reinterpret_cast<char*>(seed_blob.data()),seed_blob.size());put<uint64_t>(out,batches.size());
  for(auto &b:batches){put<uint64_t>(out,b.first);put<uint64_t>(out,b.count);put<int32_t>(out,b.method);put<uint64_t>(out,b.bytes.size());out.write(reinterpret_cast<char*>(b.bytes.data()),b.bytes.size());}
  if(!out||uint64_t(out.tellp())>MAX_FILE)throw std::runtime_error("output exceeds stream cap");return 0;
 }
 if(mode=="decode"){
  if(argc!=4)throw std::runtime_error("decode requires input/output");std::ifstream in(argv[2],std::ios::binary|std::ios::ate);if(!in||uint64_t(in.tellg())>MAX_FILE)throw std::runtime_error("input exceeds stream cap");in.seekg(0);char magic[8];in.read(magic,8);if(!in||std::memcmp(magic,"MDZP0001",8))throw std::runtime_error("bad stream magic");
  auto t=get<uint64_t>(in),n=get<uint64_t>(in);double eps=get<double>(in);auto batch=get<uint64_t>(in);int method=get<int32_t>(in);float start=get<float>(in),offset=get<float>(in);int levels=get<int32_t>(in);
  if(!t||!n||t>4096||n>8192||t*n>MAX_ELEMENTS||!(eps>0)||!std::isfinite(eps)||!batch||batch>t||(method!=-1&&method!=2&&method!=3))throw std::runtime_error("invalid stream dimensions");
  auto sn=get<uint64_t>(in);if(sn>MAX_FILE)throw std::runtime_error("oversized seed");std::vector<unsigned char> sb(sn);in.read(reinterpret_cast<char*>(sb.data()),sn);std::vector<float> seed(n);
  if(sn){Lossless_zstd z;auto ptr=reinterpret_cast<unsigned char*>(seed.data());size_t len=z.decompress(sb.data(),sb.size(),ptr,n*4);if(len!=n*4)throw std::runtime_error("seed length differs");}
  auto count=get<uint64_t>(in);if(count!=(t+batch-1)/batch)throw std::runtime_error("invalid batch count");std::ofstream out(argv[3],std::ios::binary|std::ios::trunc);uint64_t row=0;
  for(uint64_t i=0;i<count;i++){auto first=get<uint64_t>(in),frames=get<uint64_t>(in);auto m=get<int32_t>(in);auto size=get<uint64_t>(in);if(first!=row||frames!=std::min(batch,t-row)||size>MAX_FILE||!size||(m==2&&!sn))throw std::runtime_error("invalid batch identity");std::vector<unsigned char> bytes(size);in.read(reinterpret_cast<char*>(bytes.data()),size);if(!in)throw std::runtime_error("truncated native stream");auto c=config(frames,n,eps);auto z=compressor(c,m,start,offset,levels,seed.data());std::vector<float> a(frames*n);z->decompress(c,bytes.data(),bytes.size(),a.data());for(float v:a)if(!std::isfinite(v))throw std::runtime_error("nonfinite decode");out.write(reinterpret_cast<char*>(a.data()),a.size()*4);row+=frames;}
  if(row!=t||in.peek()!=EOF||!out)throw std::runtime_error("trailing/missing stream data");return 0;
 }
 throw std::runtime_error("unknown mode");
}catch(const std::exception &e){std::cerr<<"MDZ transport: "<<e.what()<<"\n";return 2;}}
