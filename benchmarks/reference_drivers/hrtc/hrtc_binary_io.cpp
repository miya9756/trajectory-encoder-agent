// Binary I/O driver for the unchanged GPL-3 HRTC author core.
// This driver lives with external author source, outside the project Git tree.
#include <algorithm>
#include <cmath>
#include <map>
#include <cstring>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <limits>
#include "source/common.hpp"
#include "source/compressor.hpp"
#include "source/decompressor.hpp"
static void need(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
int main(int argc,char**argv){
 try{
  need(argc==11,"mode nframes numtraj error qp bound blocksize encoding input output");
  std::string mode=argv[1];uint64_t frames=std::stoull(argv[2]);uint64_t count=std::stoull(argv[3]);
  double total_error=std::stod(argv[4]),ratio=std::stod(argv[5]),bound=std::stod(argv[6]);
  uint block=std::stoul(argv[7]);int encoding=std::stoi(argv[8]);
  need(frames>=1&&frames<=4096&&count>=1&&count<=65535&&block>=1&&block<=4096,"dimensions out of bounds");
  need(std::isfinite(total_error)&&total_error>0&&std::isfinite(ratio)&&ratio>0&&ratio<1&&std::isfinite(bound)&&bound>0,"invalid numeric settings");
  double quantum=total_error*ratio*2,error=total_error*(1-ratio);
  need(bound/quantum<1073741824.0,"HRTC signed integer coordinate range exceeded");
  std::ifstream input(argv[9],std::ios::binary);std::ofstream output(argv[10],std::ios::binary|std::ios::trunc);
  need(bool(input)&&bool(output),"cannot open files");std::vector<double> frame(count);
  if(mode=="compress"){
   auto sink=[&](char*buffer,ChunkSize size){output.write(reinterpret_cast<char*>(&size),sizeof(size));if(size.compressed)output.write(buffer,size.compressed);need(bool(output),"output write failed");};
   for(uint64_t first=0;first<frames;first+=block){
    CompressorState<double> compressor(count,error,bound,quantum,1024,integer_encoding::EncodingFactory::create(encoding),sink);
    uint64_t end=std::min<uint64_t>(frames,first+block);
    for(uint64_t f=first;f<end;++f){input.read(reinterpret_cast<char*>(frame.data()),count*sizeof(double));need(input.gcount()==static_cast<std::streamsize>(count*sizeof(double)),"input frame truncated");for(double x:frame)need(std::isfinite(x)&&std::abs(x)<=bound,"source exceeds bound");compressor.addFrame(frame.data());}
    compressor.finish();
   }
   need(input.peek()==std::char_traits<char>::eof(),"input contains extra bytes");
  }else if(mode=="decompress"){
   uint64_t restored=0;
   while(restored<frames){
    bool key=true;
    auto codec=integer_encoding::EncodingFactory::create(encoding);
    size_t compressed_cap=codec->require(2*1024)*sizeof(uint32_t);
    auto source=[&](char*buffer)->ChunkSize{ChunkSize size{0,0};input.read(reinterpret_cast<char*>(&size),sizeof(size));need(input.gcount()==sizeof(size),"compressed chunk header truncated");size_t cap=key?count*sizeof(double):compressed_cap;key=false;need(size.compressed<=cap&&size.raw<=std::max<uint64_t>(count*64,8192),"compressed chunk outside decoder buffer");if(size.compressed){input.read(buffer,size.compressed);need(input.gcount()==size.compressed,"compressed chunk truncated");}return size;};
    DecompressorState<double> decoder(count,quantum,1024,codec,source);uint block_frames=0;
    while(decoder.readFrame(frame.data())){need(restored<frames,"decoder produced excess frames");for(double x:frame)need(std::isfinite(x),"nonfinite decoded value");output.write(reinterpret_cast<char*>(frame.data()),count*sizeof(double));need(bool(output),"decoded output write failed");++restored;++block_frames;}
    need(block_frames>0&&block_frames<=block,"decoded block has wrong frame count");
   }
   need(input.peek()==std::char_traits<char>::eof(),"compressed stream contains extra bytes");
  }else throw std::runtime_error("unknown mode");
  output.flush();need(bool(output),"output flush failed");return 0;
 }catch(const std::exception&e){std::cerr<<"HRTC binary I/O: "<<e.what()<<std::endl;return 2;}
}
