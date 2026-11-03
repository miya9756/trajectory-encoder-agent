// Binary-I/O and bounds adapter by trajectory-encoder-agent contributors (2026).
// The separately included PFPL numerical cores are unchanged upstream BSD-3-Clause source.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" int pfpl_encode_once(const unsigned char*, int, unsigned char*, float);
extern "C" int pfpl_decode_once(const unsigned char*, unsigned char*);
namespace {
constexpr size_t CS = 16384, MAX = 12u << 20;
std::vector<unsigned char> read(const char* name, size_t cap) {
 std::ifstream f(name,std::ios::binary|std::ios::ate);
 if(!f)throw std::runtime_error("input open failed");
 auto len=f.tellg();if(len<=0||static_cast<uint64_t>(len)>cap)throw std::runtime_error("input cap");
 std::vector<unsigned char> a(static_cast<size_t>(len));f.seekg(0);f.read(reinterpret_cast<char*>(a.data()),len);
 if(!f)throw std::runtime_error("short read");return a;
}
void write(const char* name,const std::vector<unsigned char>& a,size_t len) {
 std::ofstream f(name,std::ios::binary|std::ios::trunc);if(!f)throw std::runtime_error("output open failed");
 f.write(reinterpret_cast<const char*>(a.data()),static_cast<std::streamsize>(len));if(!f)throw std::runtime_error("short write");
}
size_t validate(const std::vector<unsigned char>& a) {
 if(a.size()<18)throw std::runtime_error("truncated PFPL header");
 int64_t size=0;float tolerance=0;std::memcpy(&size,a.data(),8);std::memcpy(&tolerance,a.data()+8,4);
 if(size<=0||size%4||static_cast<uint64_t>(size)>MAX||!std::isfinite(tolerance)||tolerance<std::numeric_limits<float>::min())throw std::runtime_error("invalid PFPL header");
 const size_t count=(size+CS-1)/CS,header=16+2*count;if(a.size()<header)throw std::runtime_error("truncated PFPL chunks");
 size_t bytes=header;
 for(size_t i=0;i<count;++i){uint16_t v;std::memcpy(&v,a.data()+16+2*i,2);const size_t raw=std::min(CS,static_cast<size_t>(size)-i*CS);if(v==0||v>raw)throw std::runtime_error("invalid PFPL chunk length");bytes+=v;}
 if(bytes!=a.size())throw std::runtime_error("PFPL stream length/trailing mismatch");return static_cast<size_t>(size);
}
}
int main(int argc,char** argv) {
 try {
  if(argc!=4&&argc!=5)throw std::runtime_error("usage: encode input output tolerance | decode input output");
  const std::string mode=argv[1];
  if(mode=="encode"&&argc==5){
   auto input=read(argv[2],MAX);if(input.size()%4)throw std::runtime_error("f32 input length");
   char* end=nullptr;const float eb=std::strtof(argv[4],&end);if(!end||*end||!std::isfinite(eb)||eb<std::numeric_limits<float>::min())throw std::runtime_error("normal positive f32 tolerance required");
   const size_t chunks=(input.size()+CS-1)/CS;std::vector<unsigned char> output(16+2*chunks+chunks*CS,0);
   const int size=pfpl_encode_once(input.data(),static_cast<int>(input.size()),output.data(),eb);
   if(size<=0||static_cast<size_t>(size)>output.size())throw std::runtime_error("invalid encoded size");output.resize(size);validate(output);write(argv[3],output,output.size());
  }else if(mode=="decode"&&argc==4){
   auto input=read(argv[2],MAX+2048);const size_t size=validate(input);std::vector<unsigned char> output(size);
   const int actual=pfpl_decode_once(input.data(),output.data());if(actual<0||static_cast<size_t>(actual)!=size)throw std::runtime_error("invalid decoded size");write(argv[3],output,size);
  }else throw std::runtime_error("invalid mode/arguments");
  return 0;
 }catch(const std::exception& e){std::cerr<<"PFPL transport: "<<e.what()<<'\n';return 2;}
}
