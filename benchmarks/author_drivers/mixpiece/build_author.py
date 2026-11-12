from pathlib import Path
import os, resource, signal, subprocess, time, json, hashlib, fcntl, zipfile

ROOT = Path(__file__).resolve().parent
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
signal.alarm(900)
started = time.monotonic()
classes = ROOT / 'classes'
classes.mkdir(exist_ok=True)
native = ROOT / 'deps/native'
native.mkdir(exist_ok=True)
jar = ROOT / 'deps/zstd-jni-1.5.4-2.jar'
with zipfile.ZipFile(jar) as z:
    (native / 'libzstd-jni-1.5.4-2.so').write_bytes(z.read('linux/amd64/libzstd-jni-1.5.4-2.so'))
java = Path('/usr/lib/jvm/java-11-openjdk-amd64/bin/java')
flags = [
    '-Xms16m',
    '-Xmx192m',
    '-XX:MaxMetaspaceSize=64m',
    '-XX:CompressedClassSpaceSize=16m',
    '-XX:ReservedCodeCacheSize=16m',
    '-XX:MaxDirectMemorySize=16m',
    '-XX:ActiveProcessorCount=1',
    '-XX:+UseSerialGC',
    '-XX:CICompilerCount=2',
    '-Xss256k',
    '-XX:+ExitOnOutOfMemoryError',
]
sources = sorted((ROOT / 'source/src/main/java').rglob('*.java')) + [ROOT / 'Transport.java']
command = [
    str(java),
    *flags,
    '-m',
    'jdk.compiler/com.sun.tools.javac.Main',
    '--release',
    '8',
    '-cp',
    str(jar),
    '-d',
    str(classes),
    *map(str, sources),
]
with Path('/tmp/trajectory-baseline-one-build.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    with (ROOT / 'compile.log').open('w') as log:
        r = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=850)
    if r.returncode:
        raise RuntimeError((ROOT / 'compile.log').read_text()[-3000:])
with zipfile.ZipFile(ROOT / 'mixpiece-transport.jar', 'w', compression=zipfile.ZIP_DEFLATED) as out:
    for path in sorted(classes.rglob('*.class')):
        info = zipfile.ZipInfo(str(path.relative_to(classes)))
        info.date_time = (2025, 3, 10, 0, 0, 0)
        info.compress_type = zipfile.ZIP_DEFLATED
        out.writestr(info, path.read_bytes())
    out.writestr('META-INF/LICENSE.MixPiece', (ROOT / 'source/LICENSE').read_bytes())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
files = [
    'mixpiece-transport.jar',
    'deps/zstd-jni-1.5.4-2.jar',
    'deps/native/libzstd-jni-1.5.4-2.so',
]
(ROOT / 'mixpiece_codec.deps.json').write_text(
    json.dumps(dict(schema=1, files={name: sha(ROOT / name) for name in files}), indent=2) + '\n'
)
launcher = '''#!/usr/bin/env python3
from pathlib import Path
import os,json,hashlib,sys
root=Path(__file__).resolve().parent
meta=json.loads((root/'mixpiece_codec.deps.json').read_text())
for name,digest in meta['files'].items():
 if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Mix-Piece decoder dependency changed: '+name)
for name in ['JAVA_TOOL_OPTIONS','_JAVA_OPTIONS','JDK_JAVA_OPTIONS','CLASSPATH']:os.environ.pop(name,None)
flags=FLAGS
os.execv(JAVA,[JAVA,*flags,'-Djava.io.tmpdir='+os.getcwd(),'-Djava.library.path='+str(root/'deps/native'),'-DZstdNativePath='+str(root/'deps/native/libzstd-jni-1.5.4-2.so'),'-cp',str(root/'mixpiece-transport.jar')+':'+str(root/'deps/zstd-jni-1.5.4-2.jar'),'io.github.xkitsios.Transport',*sys.argv[1:]])
'''.replace('FLAGS', repr(flags))
# Replace the final symbolic JAVA occurrences without changing env-var names.
launcher = launcher.replace(
    'os.execv(JAVA,[JAVA,', 'os.execv(' + repr(str(java)) + ',[' + repr(str(java)) + ','
)
(ROOT / 'mixpiece_codec').write_text(launcher)
(ROOT / 'mixpiece_codec').chmod(0o755)
report = dict(
    status='ready',
    one_cpu=True,
    hard_address_space_bytes=2 << 30,
    cpu_cap_seconds=600,
    wall_cap_seconds=900,
    elapsed_seconds=time.monotonic() - started,
    max_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
    command=command,
    jvm_flags=flags,
    binary=str(ROOT / 'mixpiece_codec'),
    binary_sha256=sha(ROOT / 'mixpiece_codec'),
    decoder_files_sha256={str(ROOT / name): sha(ROOT / name) for name in files},
)
(ROOT / 'build-provenance.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
