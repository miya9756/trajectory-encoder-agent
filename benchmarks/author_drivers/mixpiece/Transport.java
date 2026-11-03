package io.github.xkitsios;

// First-party binary I/O around unchanged Mix-Piece author numerical classes.
// Decoder envelope orchestration follows MixPiece.readByteArray, but uses the
// bounded Zstd frame content size instead of its guessed 2*compressed capacity.
// All segment parsers, numerical reconstruction, PLA fitting and grouping remain
// the exact author implementations (Kitsios et al., VLDB Journal 2024).
import com.github.luben.zstd.Zstd;
import java.io.*;
import java.lang.reflect.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

public final class Transport {
    static final long MAGIC=0x4d49585030303031L; // MIXP0001, big-endian envelope
    static final int CAP=32<<20, ELEMENTS=1048576;
    static void set(String name,Object value) throws Exception {
        Field f=MixPiece.class.getDeclaredField(name);f.setAccessible(true);f.set(null,value);
    }
    static Object parse(String name,ByteArrayInputStream in) throws Exception {
        Method m=MixPiece.class.getDeclaredMethod(name,ByteArrayInputStream.class);m.setAccessible(true);return m.invoke(null,in);
    }
    @SuppressWarnings("unchecked")
    static List<Point> decodeNative(byte[] payload,int expected,double expectedError) throws Exception {
        long rawSize=Zstd.decompressedSize(payload);
        if(rawSize<=0||rawSize>CAP)throw new IOException("Unknown/oversized Zstd metadata frame");
        byte[] raw=Zstd.decompress(payload,(int)rawSize);
        ByteArrayInputStream in=new ByteArrayInputStream(raw);
        double error=FloatEncoder.read(in);if(!(error>0)||!Double.isFinite(error)||error!=expectedError)throw new IOException("Bad author tolerance");
        set("epsilon",error);set("globalMinB",VariableByteEncoder.read(in));
        ArrayList<MixPieceSegment> all=new ArrayList<>();
        for(String[] pair:new String[][]{{"perBSegments","readMergedPerBSegments"},{"perASegments","readMergedPerASegments"},{"restSegments","readUnmerged"}}){
            Object segments=parse(pair[1],in);set(pair[0],segments);all.addAll((ArrayList<MixPieceSegment>)segments);
        }
        int last=VariableByteEncoder.read(in);
        if(last!=expected-1||in.available()!=0||all.isEmpty()||all.size()>expected)throw new IOException("Author partition/dimensions differ");
        boolean[] seen=new boolean[expected];
        for(MixPieceSegment segment:all){
            long at=segment.getInitTimestamp();
            if(at<0||at>=expected||seen[(int)at]||!Double.isFinite(segment.getA())||!Double.isFinite(segment.getB()))throw new IOException("Bad author segment identity");
            seen[(int)at]=true;
        }
        if(!seen[0])throw new IOException("Author initial sample absent");
        set("lastTimeStamp",(long)last);
        Method m=MixPiece.class.getDeclaredMethod("toPoints");m.setAccessible(true);
        List<Point> decoded=(List<Point>)m.invoke(null);
        if(decoded.size()!=expected)throw new IOException("Author reconstruction count differs");
        for(int i=0;i<expected;i++)if(decoded.get(i).getTimestamp()!=i||!Double.isFinite(decoded.get(i).getValue()))throw new IOException("Author reconstruction domain differs");
        return decoded;
    }
    static double[] read(Path source,int count) throws Exception {
        if(Files.size(source)!=(long)count*8)throw new IOException("Input scalar count differs");
        ByteBuffer bytes=ByteBuffer.wrap(Files.readAllBytes(source)).order(ByteOrder.LITTLE_ENDIAN);
        double[] values=new double[count];for(int i=0;i<count;i++){values[i]=bytes.getDouble();if(!Double.isFinite(values[i]))throw new IOException("Nonfinite input");}return values;
    }
    static void encode(String[] a) throws Exception {
        if(a.length!=7)throw new IOException("encode input output N T abs_error layout");
        Path input=Paths.get(a[1]),output=Paths.get(a[2]);int n=Integer.parseInt(a[3]),t=Integer.parseInt(a[4]);double error=Double.parseDouble(a[5]);
        int layout=a[6].equals("flat-nt")?0:a[6].equals("per-track")?1:-1;
        if(n<1||n>8192||t<1||t>4096||(long)n*t>ELEMENTS||layout<0||!(error>0)||!Double.isFinite(error)||(double)(float)error!=error)throw new IOException("Invalid bounded dimensions/settings");
        double[] values=read(input,n*t);for(double v:values)if(Math.abs(v/error)>1<<29)throw new IOException("Author integer quantization range exceeded");
        int streams=layout==0?1:n;long written=29;
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(output),65536))){
            out.writeLong(MAGIC);out.writeInt(n);out.writeInt(t);out.writeDouble(error);out.writeByte(layout);out.writeInt(streams);
            for(int stream=0;stream<streams;stream++){
                int count=layout==0?n*t:t,offset=layout==0?0:stream*t;
                ArrayList<Point> points=new ArrayList<>(count);for(int i=0;i<count;i++)points.add(new Point(i,values[offset+i]));
                byte[] nativeBytes=MixPiece.compress(points,error);
                written+=4L+nativeBytes.length;if(nativeBytes.length==0||written>CAP)throw new IOException("Native streams exceed byte cap");
                out.writeInt(nativeBytes.length);out.write(nativeBytes);
            }
        }
    }
    static void decode(String[] a) throws Exception {
        if(a.length!=3)throw new IOException("decode input output");Path input=Paths.get(a[1]),output=Paths.get(a[2]);
        long length=Files.size(input);if(length<29||length>CAP)throw new IOException("Bad transport length");
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(Files.newInputStream(input),65536));DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(output),65536))){
            if(in.readLong()!=MAGIC)throw new IOException("Bad Mix-Piece transport magic");
            int n=in.readInt(),t=in.readInt();double error=in.readDouble();int layout=in.readUnsignedByte(),streams=in.readInt();
            if(n<1||n>8192||t<1||t>4096||(long)n*t>ELEMENTS||layout>1||streams!=(layout==0?1:n)||!(error>0)||!Double.isFinite(error)||(double)(float)error!=error)throw new IOException("Bad Mix-Piece transport settings");
            long consumed=29;
            for(int s=0;s<streams;s++){
                int size=in.readInt();consumed+=4L+size;if(size<=0||consumed>length)throw new IOException("Bad native stream length");
                byte[] payload=new byte[size];in.readFully(payload);
                for(Point point:decodeNative(payload,layout==0?n*t:t,error))out.writeLong(Long.reverseBytes(Double.doubleToLongBits(point.getValue())));
            }
            if(consumed!=length||in.read()!=-1)throw new IOException("Trailing/missing native bytes");
        }
    }
    public static void main(String[] args) throws Exception {
        if(args.length<1)throw new IOException("Expected encode or decode");
        if(args[0].equals("encode"))encode(args);else if(args[0].equals("decode"))decode(args);else throw new IOException("Unknown command");
    }
}
