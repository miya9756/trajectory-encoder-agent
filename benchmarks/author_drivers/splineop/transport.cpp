// First-party bounded I/O and reconstruction certificate for unchanged SplineOP.
// Numerical fitting remains in the separately pinned MIT author source files.
#include <Eigen/Dense>
#include "SplineOP.h"
#include "QuadraticCost.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned read_u32(std::istream &in) {
    unsigned char b[4]; in.read(reinterpret_cast<char*>(b),4);
    if (!in) throw std::runtime_error("Truncated input header");
    return unsigned(b[0]) | unsigned(b[1])<<8 | unsigned(b[2])<<16 | unsigned(b[3])<<24;
}
static double direct_cost(const Eigen::MatrixXd &y,int a,int b,
                          const Eigen::VectorXd &pa,const Eigen::VectorXd &pb,
                          const Eigen::VectorXd &va) {
    const double L=b-a;
    Eigen::VectorXd alpha=(pb-pa-va*L)/(L*L);
    double sum=0;
    for(int t=a;t<b;++t) {
        const double u=t-a;
        sum+=(pa+va*u+alpha*(u*u)-y.col(t)).squaredNorm();
    }
    return sum;
}
static void vector_json(std::ostream &out,const Eigen::VectorXd &v) {
    out << '[';
    for(int d=0;d<v.size();++d) { if(d)out<<',';out<<v(d); }
    out << ']';
}
static int probe() {
    double worst=0;int failures=0,count=0;
    std::cout << std::setprecision(17) << "{\"cases\":[";
    for(int pattern=0;pattern<4;++pattern) {
        const int n=9,dims=3;
        Eigen::MatrixXd y(dims,n);
        for(int t=0;t<n;++t)for(int d=0;d<dims;++d)
            y(d,t)=pattern==0?1.0:1.0+.25*d+.05*t+(pattern>=2?.03*t*t:0)+(pattern==3?.08*std::sin(.7*t+d):0);
        QuadraticCost cost(y);
        for(int a=0;a<n-1;++a)for(int b=a+1;b<n;++b) {
            Eigen::VectorXd pa=y.col(a),pb=y.col(b),va(dims);
            for(int d=0;d<dims;++d)va(d)=pattern==0?0:.05+(pattern>=2?.06*a:0);
            double actual=cost.interval_cost(a,b,pa,pb,va);
            double expected=direct_cost(y,a,b,pa,pb,va);
            double error=std::abs(actual-expected),tol=1e-10*(1+y.squaredNorm()+std::abs(expected));
            worst=std::max(worst,error);if(error>tol)++failures;
            if(count++)std::cout<<',';
            std::cout<<"{\"pattern\":"<<pattern<<",\"start\":"<<a<<",\"stop\":"<<b
                     <<",\"reported\":"<<actual<<",\"direct_half_open_sse\":"<<expected
                     <<",\"error\":"<<error<<",\"tolerance\":"<<tol<<'}';
        }
    }
    std::cout<<"],\"checked\":"<<count<<",\"failures\":"<<failures<<",\"worst_absolute_error\":"<<worst<<"}\n";
    return failures?3:0;
}
static int fit(int argc,char **argv) {
    if(argc<9)throw std::runtime_error("fit INPUT OUTPUT NSTATES VARIANCE SEED BETA SPEED_WINDOWS...");
    int ns=std::stoi(argv[4]),seed=std::stoi(argv[6]);
    double variance=std::stod(argv[5]),beta=std::stod(argv[7]);
    if(ns<1||ns>9||!std::isfinite(variance)||variance<0||!std::isfinite(beta)||beta<0)
        throw std::runtime_error("Invalid bounded fit options");
    std::ifstream in(argv[2],std::ios::binary);char magic[8];in.read(magic,8);
    if(!in||std::string(magic,8)!="SPOPIN01")throw std::runtime_error("Invalid input magic");
    unsigned n=read_u32(in),dims=read_u32(in);
    if(n<3||n>64||dims!=3)throw std::runtime_error("Need 3..64 XYZ samples");
    std::vector<int> windows;
    for(int i=8;i<argc;++i) {int w=std::stoi(argv[i]);if(w<3||w>int(n))throw std::runtime_error("Invalid speed window");windows.push_back(w);}
    if(windows.empty()||windows.size()>8)throw std::runtime_error("Need 1..8 speed windows");
    Eigen::MatrixXd y(dims,n);
    for(unsigned t=0;t<n;++t)for(unsigned d=0;d<dims;++d) {
        double v;in.read(reinterpret_cast<char*>(&v),8);
        if(!in||!std::isfinite(v))throw std::runtime_error("Invalid finite XYZ input");
        y(d,t)=v;
    }
    if(in.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing input bytes");
    auto started=std::chrono::steady_clock::now();
    SplineOP model(y,ns,windows,variance,seed);model.predict(beta);
    const auto costs=model.get_costs();const auto ai=model.get_argmin_i();const auto ap=model.get_argmin_s();
    const auto states=model.get_states();const auto velocities=model.get_speeds();
    int j=0;double score=costs.col(n-1).minCoeff(&j);
    if(!std::isfinite(score))throw std::runtime_error("No finite author path");
    std::vector<int> knots{int(n)-1},stateids{j};int t=int(n)-1;
    while(t>0) {
        int s=ap(j,t),i=ai(j,t);
        if(s<0||s>=t||i<0||i>=ns||knots.size()>n)throw std::runtime_error("Invalid author backtrack");
        knots.push_back(s);stateids.push_back(i);t=s;j=i;
    }
    std::reverse(knots.begin(),knots.end());std::reverse(stateids.begin(),stateids.end());
    std::vector<Eigen::VectorXd> values;
    for(size_t k=0;k<knots.size();++k)values.push_back(states[knots[k]].col(stateids[k]));
    const double first_L=knots[1]-knots[0];
    Eigen::VectorXd v0=2*(values[1]-values[0])/first_L-velocities[knots[1]].col(stateids[1]);
    Eigen::VectorXd v=v0;double half_sse=0,propagation_error=0,scale=1+y.squaredNorm();
    for(size_t k=1;k<knots.size();++k) {
        int a=knots[k-1],b=knots[k];
        half_sse+=direct_cost(y,a,b,values[k-1],values[k],v);
        v=2*(values[k]-values[k-1])/double(b-a)-v;
        propagation_error=std::max(propagation_error,(v-velocities[b].col(stateids[k])).norm());
        scale+=values[k].squaredNorm();
    }
    double init_distance=std::numeric_limits<double>::infinity();const auto init=model.get_initSpeeds();
    for(int i=0;i<init.cols();++i)init_distance=std::min(init_distance,(v0-init.col(i)).norm());
    const double terminal_sse=(values.back()-y.col(n-1)).squaredNorm();
    const double objective=half_sse+beta*double(knots.size()-2);
    const double cert_error=std::abs(score-objective),tolerance=1e-10*(scale+std::abs(objective));
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::ofstream out(argv[3]);out<<std::setprecision(17);
    out<<"{\"version\":1,\"frames\":"<<n<<",\"dimensions\":"<<dims<<",\"knots\":[";
    for(size_t k=0;k<knots.size();++k){if(k)out<<',';out<<knots[k];}
    out<<"],\"values\":[";
    for(size_t k=0;k<values.size();++k){if(k)out<<',';vector_json(out,values[k]);}
    out<<"],\"initial_velocity\":";vector_json(out,v0);
    out<<",\"segments\":"<<knots.size()-1<<",\"author_objective\":"<<score
       <<",\"direct_half_open_sse\":"<<half_sse<<",\"terminal_sse\":"<<terminal_sse
       <<",\"all_sample_sse\":"<<half_sse+terminal_sse<<",\"objective_certificate_error\":"<<cert_error
       <<",\"objective_certificate_tolerance\":"<<tolerance<<",\"propagated_velocity_error\":"<<propagation_error
       <<",\"initial_velocity_distance\":"<<init_distance<<",\"solve_seconds\":"<<seconds
       <<",\"objective_certificate_passed\":"<<(cert_error<=tolerance&&propagation_error<=1e-8*(1+v.norm())&&init_distance<=1e-8*(1+v0.norm())?"true":"false")<<"}\n";
    if(!out)throw std::runtime_error("Output write failed");
    return 0;
}
int main(int argc,char **argv) {
    try {
        if(argc==2&&std::string(argv[1])=="--probe")return probe();
        if(argc>=2&&std::string(argv[1])=="fit")return fit(argc,argv);
        throw std::runtime_error("Use --probe or fit");
    }catch(const std::exception &e){std::cerr<<"splineop transport: "<<e.what()<<'\n';return 2;}
}
