// First-party bounded transport; upstream Draco numerical source is unchanged.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "draco/compression/decode.h"
#include "draco/compression/encode.h"

namespace {
constexpr uint64_t cap = 32u << 20;
void need(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
template<class T> T get(std::istream &in) { T value; need(bool(in.read(reinterpret_cast<char*>(&value), sizeof(value))), "truncated transport"); return value; }
template<class T> void put(std::ostream &out, const T &value) { need(bool(out.write(reinterpret_cast<const char*>(&value), sizeof(value))), "transport write failed"); }
void magic(std::istream &in, const char *wanted) { char value[8]; need(bool(in.read(value, 8)) && !std::memcmp(value, wanted, 8), "transport magic differs"); }
void dims(uint32_t n, uint32_t t, uint32_t f) { need(n && n <= 8192 && t && t <= 4096 && uint64_t(n)*t <= 1048576 && f && f <= 16384, "transport shape exceeds bounds"); }
void end(std::istream &in) { need(in.peek() == std::char_traits<char>::eof(), "trailing transport bytes"); }
using Faces = std::vector<std::array<uint32_t, 3>>;
struct Restored { std::vector<float> xyz; Faces faces; };
Faces canonical(Faces faces) {
  for(auto &face:faces) { const auto original=face; face=std::min({original,std::array<uint32_t,3>{original[1],original[2],original[0]},std::array<uint32_t,3>{original[2],original[0],original[1]}}); }
  std::sort(faces.begin(),faces.end()); return faces;
}

Restored restore(const std::string &stream, uint32_t n, uint32_t f, uint8_t mode) {
  need(stream.size() > 11 && stream.size() <= cap && stream.substr(0,5) == "DRACO", "invalid Draco stream");
  // Draco methods: MESH_SEQUENTIAL=0, MESH_EDGEBREAKER=1.
  need(mode<=1 && uint8_t(stream[7]) == 1 && uint8_t(stream[8]) == mode, "expected declared Draco mesh mode");
  draco::DecoderBuffer input; input.Init(stream.data(), stream.size());
  draco::Decoder decoder; auto status = decoder.DecodeMeshFromBuffer(&input);
  need(status.ok(), "Draco decoder failed");
  auto mesh = std::move(status).value();
  need(mesh->num_points() >= n && mesh->num_points() <= 3*f+n && mesh->num_faces() == f && mesh->num_attributes() == 2, "decoded mesh coverage differs");
  const auto *position = mesh->GetNamedAttribute(draco::GeometryAttribute::POSITION);
  const auto *ids = mesh->GetNamedAttribute(draco::GeometryAttribute::GENERIC);
  need(position && ids && position->data_type() == draco::DT_FLOAT32 && position->num_components() == 3 && ids->data_type() == draco::DT_UINT32 && ids->num_components() == 1, "decoded attributes differ");
  Restored result; result.xyz.resize(3*n); result.faces.resize(f);
  std::vector<uint8_t> seen(n, 0); std::vector<uint32_t> original(mesh->num_points());
  for (uint32_t i = 0; i < mesh->num_points(); ++i) {
    uint32_t id; float xyz[3];
    need(ids->ConvertValue<uint32_t>(ids->mapped_index(draco::PointIndex(i)), &id) && id < n, "decoded original ID domain differs");
    need(position->ConvertValue<float>(position->mapped_index(draco::PointIndex(i)), xyz), "decoded XYZ conversion failed");
    original[i]=id;
    for(int axis=0; axis<3; ++axis) need(std::isfinite(xyz[axis]), "decoded nonfinite XYZ");
    if(seen[id]) need(!std::memcmp(result.xyz.data()+3*id,xyz,12),"duplicated original ID has differing decoded XYZ");
    else { seen[id]=1; std::copy(xyz,xyz+3,result.xyz.begin()+3*id); }
  }
  need(std::all_of(seen.begin(),seen.end(),[](uint8_t value){ return value!=0; }),"decoded original ID coverage is incomplete");
  for(uint32_t i=0; i<f; ++i) {
    const auto &face=mesh->face(draco::FaceIndex(i));
    for(int j=0; j<3; ++j) { need(face[j].value() < original.size(), "decoded face domain differs"); result.faces[i][j]=original[face[j].value()]; }
  }
  return result;
}

std::string compress(const std::vector<float> &xyz, const Faces &faces, uint32_t n, int bits, uint8_t mode) {
  draco::Mesh mesh; mesh.set_num_points(n); mesh.SetNumFaces(faces.size());
  draco::GeometryAttribute position, ids;
  position.Init(draco::GeometryAttribute::POSITION, nullptr, 3, draco::DT_FLOAT32, false, 12, 0);
  ids.Init(draco::GeometryAttribute::GENERIC, nullptr, 1, draco::DT_UINT32, false, 4, 0);
  const int p=mesh.AddAttribute(position, true, n), id=mesh.AddAttribute(ids, true, n);
  need(p>=0 && id>=0, "Draco attribute creation failed");
  mesh.SetAttributeElementType(p, draco::MESH_VERTEX_ATTRIBUTE);
  mesh.SetAttributeElementType(id, draco::MESH_VERTEX_ATTRIBUTE);
  for(uint32_t i=0; i<n; ++i) { mesh.attribute(p)->SetAttributeValue(draco::AttributeValueIndex(i), xyz.data()+3*i); mesh.attribute(id)->SetAttributeValue(draco::AttributeValueIndex(i), &i); }
  for(uint32_t i=0; i<faces.size(); ++i) {
    draco::Mesh::Face face; for(int j=0; j<3; ++j) face[j]=draco::PointIndex(faces[i][j]); mesh.SetFace(draco::FaceIndex(i), face);
  }
  draco::Encoder encoder; encoder.SetSpeedOptions(5,5);
  encoder.SetEncodingMethod(mode ? draco::MESH_EDGEBREAKER_ENCODING : draco::MESH_SEQUENTIAL_ENCODING);
  encoder.SetAttributeQuantization(draco::GeometryAttribute::POSITION, bits);
  draco::EncoderBuffer output; need(encoder.EncodeMeshToBuffer(mesh, &output).ok(), "Draco encoder failed");
  need(output.size() && output.size() <= cap, "Draco frame exceeds cap");
  return std::string(output.data(), output.size());
}

int initial_bits(const std::vector<float> &xyz, uint32_t n, double epsilon) {
  float range=0;
  for(int axis=0; axis<3; ++axis) {
    float low=xyz[axis], high=low;
    for(uint32_t i=0; i<n; ++i) { const float v=xyz[3*i+axis]; need(std::isfinite(v), "source nonfinite XYZ"); low=std::min(low,v); high=std::max(high,v); }
    range=std::max(range, high-low);
  }
  need(std::isfinite(range), "float32 Draco coordinate extent overflow");
  if(range==0) range=1; // Draco's exact frozen constant-attribute convention.
  double q=std::ceil(std::log2(1+std::sqrt(3.)*double(range)/(2*epsilon)));
  return q>=30 ? 30 : q<=1 ? 1 : int(q);
}

void encode(std::istream &in, std::ostream &out) {
  magic(in,"DRAFIN01"); uint32_t n=get<uint32_t>(in), t=get<uint32_t>(in), f=get<uint32_t>(in); dims(n,t,f);
  double epsilon=get<double>(in); need(std::isfinite(epsilon) && epsilon>0, "invalid epsilon");
  Faces faces(f);
  for(auto &face: faces) { for(auto &id: face) { id=get<uint32_t>(in); need(id<n,"source face domain differs"); } need(face[0]!=face[1] && face[1]!=face[2] && face[0]!=face[2],"source face repeats IDs"); }
  std::vector<uint8_t> referenced(n,0); for(const auto &face:faces) for(auto id:face) referenced[id]=1;
  uint8_t mode=std::all_of(referenced.begin(),referenced.end(),[](uint8_t value){ return value!=0; }) ? 1 : 0;
  const Faces expected_faces=canonical(faces);
  out.write("DRAMSH02",8); put(out,n); put(out,t); put(out,f);
  uint64_t total=20; std::vector<float> xyz(3*n);
  for(uint32_t frame=0; frame<t; ++frame) {
    need(bool(in.read(reinterpret_cast<char*>(xyz.data()), xyz.size()*4)), "truncated source frame");
    int q0=initial_bits(xyz,n,epsilon); bool accepted=false;
    for(int attempt=0; attempt<3 && q0+attempt<=30; ++attempt) {
      int q=q0+attempt; auto stream=compress(xyz,faces,n,q,mode); auto decoded=restore(stream,n,f,mode);
      need(canonical(decoded.faces)==expected_faces, "Draco encoder changed oriented original triangle multiset");
      double maximum=0;
      for(uint32_t i=0; i<n; ++i) { double squared=0; for(int axis=0; axis<3; ++axis) { double delta=double(xyz[3*i+axis])-decoded.xyz[3*i+axis]; squared+=delta*delta; } maximum=std::max(maximum,std::sqrt(squared)); }
      if(maximum>epsilon) continue;
      total+=8+stream.size(); need(total<=cap,"complete Draco field exceeds32MiB");
      put(out,uint8_t(q0)); put(out,uint8_t(q)); put(out,uint8_t(attempt+1)); put(out,mode); put(out,uint32_t(stream.size())); out.write(stream.data(),stream.size()); accepted=true; break;
    }
    need(accepted, "all frozen quantization attempts failed fresh float32 Euclidean audit");
  }
  end(in);
}

void decode(std::istream &in, std::ostream &out) {
  magic(in,"DRAMSH02"); uint32_t n=get<uint32_t>(in), t=get<uint32_t>(in), f=get<uint32_t>(in); dims(n,t,f);
  out.write("DRAFOUT2",8); put(out,n); put(out,t); put(out,f); Faces faces; uint8_t first_mode=255;
  uint64_t total=20;
  for(uint32_t frame=0; frame<t; ++frame) {
    uint8_t q0=get<uint8_t>(in), q=get<uint8_t>(in), attempts=get<uint8_t>(in), mode=get<uint8_t>(in); uint32_t size=get<uint32_t>(in);
    need(q0>=1 && q<=30 && attempts>=1 && attempts<=3 && q==q0+attempts-1 && mode<=1 && size>11 && (total+=8+size)<=cap,"malformed frozen frame table");
    std::string stream(size,'\0'); need(bool(in.read(&stream[0],size)),"truncated Draco frame"); auto decoded=restore(stream,n,f,mode);
    auto current_faces=canonical(decoded.faces);
    if(frame==0) { first_mode=mode; faces=current_faces; for(const auto &face:faces) for(auto id:face) put(out,id); }
    else need(first_mode==mode && faces==current_faces,"frame mode or oriented topology multiset differs");
    out.write(reinterpret_cast<const char*>(decoded.xyz.data()),decoded.xyz.size()*4);
  }
  end(in);
}
}

int main(int argc, char **argv) {
  std::string temporary;
  try {
    uint16_t endian=1; need(*reinterpret_cast<uint8_t*>(&endian)==1 && sizeof(float)==4 && sizeof(double)==8,"little-endian IEEE binary transport required");
    need(argc==4 && (std::string(argv[1])=="encode" || std::string(argv[1])=="decode"),"usage: draco_codec encode|decode input output");
    std::ifstream input(argv[2],std::ios::binary); need(bool(input),"cannot open input"); input.seekg(0,std::ios::end); auto size=input.tellg(); need(size>0 && uint64_t(size)<=cap,"input exceeds32MiB"); input.seekg(0);
    temporary=std::string(argv[3])+".part"; std::ifstream exists(argv[3]); need(!exists,"output must be fresh"); std::ofstream output(temporary,std::ios::binary|std::ios::trunc); need(bool(output),"cannot create output");
    if(std::string(argv[1])=="encode") encode(input,output); else decode(input,output);
    output.close(); need(bool(output),"output flush failed"); need(std::rename(temporary.c_str(),argv[3])==0,"output publication failed"); return 0;
  } catch(const std::exception &error) { if(!temporary.empty()) std::remove(temporary.c_str()); std::cerr<<error.what()<<'\n'; return 2; }
}
