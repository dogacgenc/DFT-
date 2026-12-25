// Goruntu Isleme Odev: DFT, Gurultu ve Frekans Filtreleri
// C++17. Algoritmalar hazir DFT, FFT veya filtre fonksiyonu kullanmaz.
// Opsiyonel OpenCV yalnizca resim okumak icin: -DUSE_OPENCV
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef USE_OPENCV
#include <opencv2/opencv.hpp>
#endif
using namespace std;
using C = complex<double>;
using Signal = vector<double>;
using Spectrum = vector<C>;
const double PI = acos(-1.0);
const string OUT = "sonuclar/";
mt19937 rng(42); // Deneyin tekrar edilebilirligi

struct Image {
    int w, h;
    Signal p;
    Image(int W, int H): w(W), h(H), p(size_t(W)*H) {}
    double& at(int x,int y) { return p[size_t(y)*w+x]; }
    double at(int x,int y) const { return p[size_t(y)*w+x]; }
};

bool power2(size_t n) { return n && !(n & (n-1)); }
int nextPower2(int n) { int m=1; while(m<n) m*=2; return m; }
int pixel(double v) { return int(lround(clamp(v,0.0,255.0))); }

// 1. Sinus vektorunu doldur. fs: ornekleme frekansi (Hz), faz: radyan.
void sinus(Signal& x,double faz,double A,double f,double fs) {
    if(!power2(x.size()) || fs<=0) throw invalid_argument("N 2'nin kuvveti olmali, fs pozitif olmali.");
    for(size_t i=0;i<x.size();i++) x[i]=A*sin(2*PI*f*i/fs+faz);
}
// 2. Genlige gore [-A*r, A*r] araliginda duzgun dagilimli gurultu.
Signal noise1D(const Signal& x,double r) {
    if(r<0 || r>1) throw invalid_argument("Gurultu orani [0,1] olmali.");
    double A=0; for(double v:x) A=max(A,abs(v));
    uniform_real_distribution<double> d(-A*r,A*r);
    Signal y=x; for(double& v:y) v+=d(rng); return y;
}
// 3. Gauss ve medyan filtreleri (sinirda en yakin ornegi kullan).
Signal gauss1D(const Signal& x) {
    const int k[]={1,4,6,4,1}; Signal y(x.size());
    for(int i=0;i<(int)x.size();i++)
        for(int j=-2;j<=2;j++) y[i]+=k[j+2]*x[clamp(i+j,0,(int)x.size()-1)]/16.0;
    return y;
}
Signal median1D(const Signal& x) {
    Signal y(x.size());
    for(int i=0;i<(int)x.size();i++){
        double a[5]; for(int j=-2;j<=2;j++) a[j+2]=x[clamp(i+j,0,(int)x.size()-1)];
        sort(a,a+5); y[i]=a[2];
    } return y;
}
// 4. Kendi radix-2 Cooley-Tukey algoritmamizla DFT/ters DFT.
// Bit tersleme, kelebek islemleri ve ters donusumde 1/N olcegi.
void fft(Spectrum& a,bool inverse=false) {
    size_t n=a.size(); if(!power2(n)) throw invalid_argument("FFT boyutu 2'nin kuvveti olmali.");
    for(size_t i=1,j=0;i<n;i++){
        size_t bit=n>>1;
        for(;j&bit;bit>>=1) j^=bit;
        j^=bit; if(i<j) swap(a[i],a[j]);
    }
    for(size_t len=2;len<=n;len*=2){
        C root=polar(1.0,(inverse?2:-2)*PI/len);
        for(size_t i=0;i<n;i+=len){
            C w(1,0);
            for(size_t j=0;j<len/2;j++){
                C u=a[i+j],v=a[i+j+len/2]*w;
                a[i+j]=u+v; a[i+j+len/2]=u-v; w*=root;
            }
        }
        if(len==n) break;
    }
    if(inverse) for(auto& v:a) v/=double(n);
}
Spectrum dft(const Signal& x) { Spectrum X(x.begin(),x.end()); fft(X); return X; }
Signal idft(Spectrum X) { fft(X,true); Signal x; for(C v:X) x.push_back(v.real()); return x; }
double amplitude(const Spectrum& X,size_t k) {
    return abs(X[k])*(k==0||k==X.size()/2?1.0:2.0)/X.size();
}
Signal harmonics(const Spectrum& X) {
    Signal a(X.size()/2+1); for(size_t k=0;k<a.size();k++) a[k]=amplitude(X,k); return a;
}
// 6. Esik altindaki harmonikleri sifirla (negatif frekanslar da simetrik).
Signal frequencyFilter(Spectrum X,double threshold) {
    for(size_t k=0;k<X.size();k++) if(amplitude(X,k)<threshold) X[k]=C(0,0);
    return idft(X);
}
double mse(const Signal& a,const Signal& b) {
    if(a.size()!=b.size() || a.empty()) throw invalid_argument("Boyut uyusmuyor.");
    double s=0; for(size_t i=0;i<a.size();i++) s+=pow(a[i]-b[i],2); return s/a.size();
}
double mean(const Signal& x) { double s=0; for(double v:x) s+=v; return s/x.size(); }
double zncc(const Signal& a,const Signal& b) {
    double ma=mean(a),mb=mean(b),ab=0,aa=0,bb=0;
    for(size_t i=0;i<a.size();i++){
        double x=a[i]-ma,y=b[i]-mb; ab+=x*y; aa+=x*x; bb+=y*y;
    }
    return aa>0 && bb>0 ? clamp(ab/sqrt(aa*bb),-1.0,1.0) : numeric_limits<double>::quiet_NaN();
}
void metrics(ostream& out,const string& name,const Signal& a,const Signal& b) {
    double m=mse(a,b),mae=0; for(size_t i=0;i<a.size();i++) mae+=abs(a[i]-b[i]);
    out<<name<<','<<zncc(a,b)<<','<<mae/a.size()<<','<<m<<','<<sqrt(m)<<','
       <<(m>0?10*log10(255.0*255/m):numeric_limits<double>::infinity())<<'\n';
}
// Grafik ve ham veri ciktilari (SVG, CSV). Zaman ya da frekans ekseni.
void graph(const string& name,const Signal& y,double dx,const string& axis) {
    ofstream csv(OUT+name+".csv"); csv<<setprecision(12)<<"x,y\n";
    double lo=min(0.0,*min_element(y.begin(),y.end())),hi=max(0.0,*max_element(y.begin(),y.end()));
    if(hi==lo) hi=lo+1;
    ofstream s(OUT+name+".svg");
    s<<"<svg xmlns='http://www.w3.org/2000/svg' width='900' height='310' viewBox='0 0 900 310'>"
     <<"<rect width='900' height='310' fill='white'/><g font-family='sans-serif' font-size='12' fill='#344054'>"
     <<"<text x='65' y='18'>"<<name<<"</text><text x='450' y='300'>"<<axis<<"</text>";
    for(int i=0;i<=4;i++){
        double v=lo+(hi-lo)*i/4, py=260-220.0*i/4;
        s<<"<line x1='65' y1='"<<py<<"' x2='880' y2='"<<py<<"' stroke='#e2e8f0'/>"
         <<"<text x='5' y='"<<py+4<<"'>"<<setprecision(4)<<v<<"</text>";
        double px=65+815.0*i/4;
        s<<"<text x='"<<px-8<<"' y='278'>"<<dx*(y.size()-1)*i/4<<"</text>";
    }
    s<<"</g><polyline fill='none' stroke='#2563a5' stroke-width='1.3' points='";
    for(size_t i=0;i<y.size();i++){
        csv<<i*dx<<','<<y[i]<<'\n';
        s<<65+815.0*i/max(size_t(1),y.size()-1)<<','<<260-220*(y[i]-lo)/(hi-lo)<<' ';
    }
    s<<"'/></svg>";
}
// 7. 2D DFT: satir ve sutun FFT; sifir dolgusu ile 2'nin kuvvetine tamamla.
struct HarmonicImage { int w,h,ow,oh; Spectrum p; };
void fft2(HarmonicImage& H,bool inverse=false) {
    Spectrum row(H.w),col(H.h);
    for(int y=0;y<H.h;y++){
        for(int x=0;x<H.w;x++) row[x]=H.p[size_t(y)*H.w+x];
        fft(row,inverse);
        for(int x=0;x<H.w;x++) H.p[size_t(y)*H.w+x]=row[x];
    }
    for(int x=0;x<H.w;x++){
        for(int y=0;y<H.h;y++) col[y]=H.p[size_t(y)*H.w+x];
        fft(col,inverse);
        for(int y=0;y<H.h;y++) H.p[size_t(y)*H.w+x]=col[y];
    }
}
HarmonicImage dft2(const Image& in) {
    int w=nextPower2(in.w),h=nextPower2(in.h);
    HarmonicImage H{w,h,in.w,in.h,Spectrum(size_t(w)*h)};
    for(int y=0;y<in.h;y++) for(int x=0;x<in.w;x++) H.p[size_t(y)*w+x]=in.at(x,y);
    fft2(H); return H;
}
Image idft2(HarmonicImage H) {
    fft2(H,true); Image im(H.ow,H.oh);
    for(int y=0;y<im.h;y++) for(int x=0;x<im.w;x++) im.at(x,y)=H.p[size_t(y)*H.w+x].real();
    return im;
}
// Log genlik spektrumu, DC merkeze kaydirilir. Ortak olcek karsilastirma icin.
Image spectrumImage(const HarmonicImage& H,double scale) {
    Image im(H.w,H.h);
    for(int y=0;y<H.h;y++) for(int x=0;x<H.w;x++)
        im.at((x+H.w/2)%H.w,(y+H.h/2)%H.h)=255*log1p(abs(H.p[size_t(y)*H.w+x]))/scale;
    return im;
}
// 8. Gauss ve salt & pepper gurultusu.
Image gaussianNoise(Image im,double sigma) {
    if(sigma<0) throw invalid_argument("Sigma negatif olamaz.");
    if(sigma==0) return im;
    normal_distribution<double> d(0,sigma);
    for(double& p:im.p) p=pixel(p+d(rng));
    return im;
}
Image saltPepper(Image im,double r) {
    if(r<0||r>1) throw invalid_argument("Oran [0,1] olmali.");
    uniform_real_distribution<double> d(0,1);
    for(double& p:im.p){ double u=d(rng); if(u<r/2) p=0; else if(u<r) p=255; }
    return im;
}
// 10. Ideal radyal frekans maskeleri. D1,D2: dongu/piksel.
enum Filter { LOW,HIGH,BANDPASS,BANDREJECT };
HarmonicImage filter2(HarmonicImage H,Filter type,double D1,double D2) {
    if(D1<0 || D2<=D1) throw invalid_argument("0 <= D1 < D2 olmali.");
    for(int y=0;y<H.h;y++) for(int x=0;x<H.w;x++){
        double u=double(min(x,H.w-x))/H.w, v=double(min(y,H.h-y))/H.h;
        double d=hypot(u,v); bool keep=false;
        switch(type){
            case LOW: keep=d<=D1; break;
            case HIGH: keep=d>D1; break;
            case BANDPASS: keep=d>D1 && d<=D2; break;
            case BANDREJECT: keep=!(d>D1 && d<=D2); break;
        }
        if(!keep) H.p[size_t(y)*H.w+x]=0;
    } return H;
}
// BMP kaydetme: kutuphane gerektirmez; signed filtreler icin gosterim ofseti.
void le(ofstream& f,uint32_t v,int bytes) { for(int i=0;i<bytes;i++) f.put(char((v>>(8*i))&255)); }
void saveBMP(const string& name,const Image& im,double offset=0) {
    ofstream f(OUT+name+".bmp",ios::binary);
    if(!f) throw runtime_error("BMP yazilamadi.");
    uint32_t stride=(3*im.w+3)&~3u, size=stride*im.h;
    f.write("BM",2); le(f,54+size,4); le(f,0,4); le(f,54,4); le(f,40,4);
    le(f,im.w,4); le(f,im.h,4); le(f,1,2); le(f,24,2); le(f,0,4); le(f,size,4);
    le(f,2835,4); le(f,2835,4); le(f,0,4); le(f,0,4);
    for(int y=im.h-1;y>=0;y--){
        for(int x=0;x<im.w;x++){ char p=char(pixel(im.at(x,y)+offset)); f.put(p); f.put(p); f.put(p); }
        for(unsigned j=3*im.w;j<stride;j++) f.put(0);
    }
}
// PGM okuyucu (OpenCV olmadan P2/P5, 8-bit).
string token(istream& f) {
    string t; while(f>>t){if(t[0]=='#'){f.ignore(numeric_limits<streamsize>::max(),'\n');}else return t;}
    throw runtime_error("PGM eksik veya gecersiz.");
}
Image readImage(const string& filename) {
#ifdef USE_OPENCV
    cv::Mat m=cv::imread(filename,cv::IMREAD_GRAYSCALE);
    if(m.empty()) throw runtime_error("Resim acilamadi: "+filename);
    Image im(m.cols,m.rows);
    for(int y=0;y<im.h;y++) for(int x=0;x<im.w;x++) im.at(x,y)=m.at<unsigned char>(y,x);
    return im;
#else
    ifstream f(filename,ios::binary); if(!f) throw runtime_error("Resim acilamadi: "+filename);
    string magic=token(f); int w=stoi(token(f)),h=stoi(token(f)),mx=stoi(token(f));
    if(w<=0||h<=0||mx<1||mx>255||(magic!="P2"&&magic!="P5")) throw runtime_error("8-bit PGM bekleniyor.");
    Image im(w,h);
    if(magic=="P5"){
        char sep; f.get(sep); if(sep=='\r' && f.peek()=='\n') f.get();
        for(double& p:im.p){int v=f.get(); if(v<0||v>mx) throw runtime_error("Gecersiz PGM pikseli."); p=255.0*v/mx;}
    } else for(double& p:im.p){int v=stoi(token(f)); if(v<0||v>mx) throw runtime_error("Gecersiz PGM pikseli."); p=255.0*v/mx;}
    return im;
#endif
}
// Resim verilmediginde kullanilan 256x256 yapay test goruntusu.
Image demoImage() {
    Image im(256,256);
    for(int y=0;y<256;y++) for(int x=0;x<256;x++){
        double p=45+0.28*x+0.12*y;
        if(x>=24&&x<110&&y>=25&&y<105) p=205;
        if(hypot(x-181,y-72)<37) p=230;
        if(x>=28&&x<111&&y>=143&&y<229) p=35+25*((x-28)/5%2);
        if(x>=139&&x<232&&y>=145&&y<226) p=165+26*sin(2*PI*x/9)+20*sin(2*PI*y/15);
        im.at(x,y)=pixel(p);
    }
    return im;
}
Image clipped(Image im) { for(double& p:im.p) p=pixel(p); return im; }
int main(int argc,char** argv) try {
    filesystem::create_directories(OUT);
    const int N=1024; const double fs=1024, r=0.25, threshold=1.0;
    Signal clean(N),s50(N),s30(N),sumClean(N),sumNoisy(N);
    sinus(clean,0,10,20,fs); sinus(s50,0,12,50,fs); sinus(s30,0,5,30,fs);
    Signal noisy=noise1D(clean,r),g=gauss1D(noisy),m=median1D(g);
    auto timeGraph=[&](string name,const Signal& a){graph(name,a,1/fs,"t (s)");};
    auto freqGraph=[&](string name,const Signal& a){graph(name,harmonics(dft(a)),fs/N,"f (Hz)");};
    timeGraph("01_sinus",clean); timeGraph("02_gurultulu",noisy);
    timeGraph("03_gauss",g); timeGraph("03_gauss_medyan",m);
    freqGraph("04_temiz_dft",clean); freqGraph("04_gurultulu_dft",noisy);
    Signal n50=noise1D(s50,r),n30=noise1D(s30,r);
    for(int i=0;i<N;i++){sumClean[i]=s50[i]+s30[i];sumNoisy[i]=n50[i]+n30[i];}
    ofstream sm(OUT+"sinyal_mse.csv"); sm<<"durum,once,sonra\n";
    sm<<setprecision(9)<<"Gauss,"<<mse(clean,noisy)<<','<<mse(clean,g)<<'\n'
       <<"Gauss+Medyan,"<<mse(clean,noisy)<<','<<mse(clean,m)<<'\n';
    auto experiment=[&](string name,const Signal& a,const Signal& ref){
        timeGraph("05_"+name,a); freqGraph("05_"+name+"_dft",a);
        Signal recovered=frequencyFilter(dft(a),threshold);
        timeGraph("06_"+name+"_filtreli",recovered); freqGraph("06_"+name+"_dft",recovered);
        sm<<name<<','<<mse(ref,a)<<','<<mse(ref,recovered)<<'\n';
    };
    experiment("50Hz",n50,s50); experiment("30Hz",n30,s30); experiment("toplam",sumNoisy,sumClean);
    Image original=argc>1?readImage(argv[1]):demoImage();
    Image gn=gaussianNoise(original,18), sp=saltPepper(original,0.08);
    vector<Image> ims={original,gn,sp}; vector<string> names={"orijinal","gauss","saltpepper"};
    vector<HarmonicImage> hs; double scale=0;
    for(const auto& im:ims){hs.push_back(dft2(im));for(C v:hs.back().p) scale=max(scale,log1p(abs(v)));}
    if(scale==0) scale=1;
    ofstream imet(OUT+"goruntu_metrikleri.csv"); imet<<setprecision(9)<<"durum,ZNCC,MAE,MSE,RMSE,PSNR\n";
    ofstream filterstats(OUT+"filtre_ortalamalari.csv"); filterstats<<"durum,filtre,ham_ortalama\n";
    const double D1=0.09,D2=0.20;
    const string types[]={"low_pass","high_pass","band_pass","band_reject"};
    for(int i=0;i<3;i++){
        saveBMP("08_"+names[i],ims[i]);
        saveBMP("08_"+names[i]+"_spektrum",spectrumImage(hs[i],scale));
        Image inv=idft2(hs[i]); saveBMP("09_"+names[i]+"_idft",inv);
        metrics(imet,names[i]+"_idft",original.p,clipped(inv).p);
        // 9. Yalniz IDFT gurultuyu geri getirir. Low-pass + IDFT ile iyilestirme.
        for(int k=0;k<4;k++){
            Image res=idft2(filter2(hs[i],Filter(k),D1,D2));
            filterstats<<names[i]<<','<<types[k]<<','<<mean(res.p)<<'\n';
            saveBMP("10_"+names[i]+"_"+types[k],res,(k==HIGH||k==BANDPASS)?128:0);
            if(k==LOW) metrics(imet,names[i]+"_lowpass_idft",original.p,clipped(res).p);
        }
    }
    // DFT/IDFT dogrulama: geri donusum hatasi (yuvarlamadan once).
    double e1=mse(clean,idft(dft(clean))), e2=mse(original.p,idft2(hs[0]).p);
    cout<<setprecision(12)<<"1D round-trip MSE = "<<e1<<"\n2D round-trip MSE = "<<e2<<'\n';
    if(e1>1e-15||e2>1e-12) throw runtime_error("Donusum dogrulamasi basarisiz.");
    cout<<"Butun grafikler, BMP ve metrikler sonuclar/ klasorune yazildi.\n";
    return 0;
} catch(const exception& e){cerr<<"Hata: "<<e.what()<<'\n';return 1;}
