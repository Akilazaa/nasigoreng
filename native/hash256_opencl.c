/*
 * hash256_opencl.c — multi-device-aware OpenCL miner for HASH256.
 *
 * Standalone binary, called by lib/opencl-miner.js via child_process.spawn.
 * One binary process = one GPU device. Multi-GPU mining is orchestrated from
 * JS by spawning N processes in parallel, each with a different
 * `device_index` and `base_nonce` (so nonce sub-spaces never overlap).
 *
 * Usage:
 *   hash256-opencl --list-devices
 *       Print JSON: {"count": N, "devices": ["name0", "name1", ...]} and exit.
 *
 *   hash256-opencl <challenge_hex> <difficulty_hex> <batch_size>
 *                  [device_index] [base_nonce]
 *       Run mining loop on device[device_index] (default 0). If
 *       base_nonce is given (decimal string), start from that nonce
 *       instead of a time-based random value.
 *
 * Output JSON-per-line on stdout:
 *   {"type":"info","device":"NVIDIA RTX 4080","index":0}     (once at startup)
 *   {"type":"progress","hashes":"<u64>","hashrate":<float>}  (every ~0.5s)
 *   {"type":"found","nonce":"<u64>","hash":"0x...","hashes":"<u64>"}
 */

#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK_CL(x, msg) do { cl_int _err = (x); if (_err != CL_SUCCESS) { fprintf(stderr, "%s: %d\n", msg, _err); return 1; } } while (0)
#define MAX_DEVICES 16

typedef struct {
  uint32_t found;
  uint32_t nonce_lo;
  uint32_t nonce_hi;
  uint32_t hash[8];
} Result;

static const char *KERNEL =
"#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable\n"
"typedef struct{uint found;uint nonce_lo;uint nonce_hi;uint hash[8];} Result;\n"
"__constant ulong RC[24]={0x0000000000000001UL,0x0000000000008082UL,0x800000000000808aUL,0x8000000080008000UL,0x000000000000808bUL,0x0000000080000001UL,0x8000000080008081UL,0x8000000000008009UL,0x000000000000008aUL,0x0000000000000088UL,0x0000000080008009UL,0x000000008000000aUL,0x000000008000808bUL,0x800000000000008bUL,0x8000000000008089UL,0x8000000000008003UL,0x8000000000008002UL,0x8000000000000080UL,0x000000000000800aUL,0x800000008000000aUL,0x8000000080008081UL,0x8000000000008080UL,0x0000000080000001UL,0x8000000080008008UL};\n"
"__constant int R[24]={1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};\n"
"__constant int P[24]={10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};\n"
"uint bswap32(uint v){return ((v&255U)<<24)|((v&65280U)<<8)|((v&16711680U)>>8)|((v&4278190080U)>>24);}\n"
"ulong rotl64(ulong x,int s){return rotate(x,(ulong)s);}\n"
"void keccakf(ulong st[25]){int i,j,r;ulong t,bc[5];for(r=0;r<24;r++){for(i=0;i<5;i++)bc[i]=st[i]^st[i+5]^st[i+10]^st[i+15]^st[i+20];for(i=0;i<5;i++){t=bc[(i+4)%5]^rotl64(bc[(i+1)%5],1);for(j=0;j<25;j+=5)st[j+i]^=t;}t=st[1];for(i=0;i<24;i++){j=P[i];bc[0]=st[j];st[j]=rotl64(t,R[i]);t=bc[0];}for(j=0;j<25;j+=5){for(i=0;i<5;i++)bc[i]=st[j+i];for(i=0;i<5;i++)st[j+i]^=(~bc[(i+1)%5])&bc[(i+2)%5];}st[0]^=RC[r];}}\n"
"int below(uint h[8],__global const uint *d){for(int i=0;i<8;i++){if(h[i]<d[i])return 1;if(h[i]>d[i])return 0;}return 0;}\n"
"__kernel void mine(__global const uint *challenge,__global const uint *difficulty,ulong base,__global Result *out){size_t gid=get_global_id(0);ulong nonce=base+(ulong)gid;ulong st[25];for(int i=0;i<25;i++)st[i]=0UL;st[0]=((ulong)challenge[1]<<32)|challenge[0];st[1]=((ulong)challenge[3]<<32)|challenge[2];st[2]=((ulong)challenge[5]<<32)|challenge[4];st[3]=((ulong)challenge[7]<<32)|challenge[6];uint lo=(uint)(nonce&0xffffffffUL);uint hi=(uint)(nonce>>32);st[7]=((ulong)bswap32(lo)<<32)|bswap32(hi);st[8]=1UL;st[16]=0x8000000000000000UL;keccakf(st);uint h[8];h[0]=bswap32((uint)(st[0]&0xffffffffUL));h[1]=bswap32((uint)(st[0]>>32));h[2]=bswap32((uint)(st[1]&0xffffffffUL));h[3]=bswap32((uint)(st[1]>>32));h[4]=bswap32((uint)(st[2]&0xffffffffUL));h[5]=bswap32((uint)(st[2]>>32));h[6]=bswap32((uint)(st[3]&0xffffffffUL));h[7]=bswap32((uint)(st[3]>>32));if(below(h,difficulty)){if(atomic_cmpxchg((volatile __global unsigned int *)&out->found,0U,1U)==0U){out->nonce_lo=lo;out->nonce_hi=hi;for(int i=0;i<8;i++)out->hash[i]=h[i];}}}\n";

static int hex_nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static int parse_hex32(const char *hex, unsigned char out[32]) {
  if (hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex += 2;
  if (strlen(hex) != 64) return 0;
  for (int i = 0; i < 32; i++) {
    int hi = hex_nibble(hex[i * 2]);
    int lo = hex_nibble(hex[i * 2 + 1]);
    if (hi < 0 || lo < 0) return 0;
    out[i] = (unsigned char)((hi << 4) | lo);
  }
  return 1;
}

static uint32_t le32(const unsigned char *p) {
  return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t be32(const unsigned char *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]);
}

static void print_hash(uint32_t h[8]) {
  printf("0x");
  for (int i = 0; i < 8; i++) printf("%08x", h[i]);
}

/* Print s as JSON-escaped string (handles \ and " and control chars). */
static void print_json_string(const char *s) {
  putchar('"');
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    if (*p == '"' || *p == '\\') { putchar('\\'); putchar(*p); }
    else if (*p < 0x20) printf("\\u%04x", *p);
    else putchar(*p);
  }
  putchar('"');
}

/* Enumerate all GPU devices on default platform.
 * Returns the count, fills devices[] and names[] up to MAX_DEVICES.
 * Caller must free names[i] strings. */
static int enumerate_devices(cl_platform_id *out_platform,
                             cl_device_id devices[MAX_DEVICES],
                             char *names[MAX_DEVICES]) {
  cl_int err;
  cl_uint platform_count = 0;
  CHECK_CL(clGetPlatformIDs(0, NULL, &platform_count), "clGetPlatformIDs(count)");
  if (platform_count == 0) {
    fprintf(stderr, "no OpenCL platform found\n");
    return -1;
  }
  cl_platform_id platforms[8];
  if (platform_count > 8) platform_count = 8;
  CHECK_CL(clGetPlatformIDs(platform_count, platforms, NULL), "clGetPlatformIDs(list)");

  /* Pick the first platform that has at least one GPU. */
  cl_platform_id platform = NULL;
  cl_uint device_count = 0;
  for (cl_uint i = 0; i < platform_count; i++) {
    err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, MAX_DEVICES, devices, &device_count);
    if (err == CL_SUCCESS && device_count > 0) {
      platform = platforms[i];
      break;
    }
  }
  if (!platform || device_count == 0) {
    fprintf(stderr, "no OpenCL GPU device found across %u platform(s)\n", platform_count);
    return -1;
  }
  if (device_count > MAX_DEVICES) device_count = MAX_DEVICES;

  /* Fetch each device name. */
  for (cl_uint i = 0; i < device_count; i++) {
    size_t name_size = 0;
    clGetDeviceInfo(devices[i], CL_DEVICE_NAME, 0, NULL, &name_size);
    if (name_size == 0) name_size = 16;
    names[i] = (char *)malloc(name_size + 1);
    if (!names[i]) { fprintf(stderr, "OOM\n"); return -1; }
    if (clGetDeviceInfo(devices[i], CL_DEVICE_NAME, name_size, names[i], NULL) != CL_SUCCESS) {
      strcpy(names[i], "<unknown>");
    } else {
      names[i][name_size] = '\0';
    }
  }

  *out_platform = platform;
  return (int)device_count;
}

int main(int argc, char **argv) {
  /* Mode: --list-devices */
  if (argc >= 2 && strcmp(argv[1], "--list-devices") == 0) {
    cl_platform_id platform;
    cl_device_id devices[MAX_DEVICES];
    char *names[MAX_DEVICES] = {0};
    int count = enumerate_devices(&platform, devices, names);
    if (count < 0) {
      printf("{\"count\":0,\"devices\":[]}\n");
      return 1;
    }
    printf("{\"count\":%d,\"devices\":[", count);
    for (int i = 0; i < count; i++) {
      if (i) putchar(',');
      print_json_string(names[i]);
      free(names[i]);
    }
    printf("]}\n");
    return 0;
  }

  /* Mode: mining */
  if (argc < 4) {
    fprintf(stderr, "usage:\n");
    fprintf(stderr, "  %s --list-devices\n", argv[0]);
    fprintf(stderr, "  %s <challenge_hex> <difficulty_hex> <batch_size> [device_index] [base_nonce]\n", argv[0]);
    return 2;
  }

  unsigned char challenge_bytes[32], difficulty_bytes[32];
  if (!parse_hex32(argv[1], challenge_bytes) || !parse_hex32(argv[2], difficulty_bytes)) {
    fprintf(stderr, "challenge/difficulty must be 32-byte hex\n");
    return 2;
  }

  size_t batch = (size_t)strtoull(argv[3], NULL, 10);
  if (batch < 65536) batch = 65536;
  batch = (batch / 64) * 64;

  int device_index = (argc >= 5) ? (int)strtol(argv[4], NULL, 10) : 0;
  if (device_index < 0) device_index = 0;

  /* Optional base nonce override (multi-GPU orchestrator passes per-device offset). */
  uint64_t base;
  int base_from_arg = 0;
  if (argc >= 6) {
    base = strtoull(argv[5], NULL, 10);
    base_from_arg = 1;
  } else {
    base = ((uint64_t)time(NULL) << 32) ^ (uint64_t)clock();
  }

  uint32_t challenge[8], difficulty[8];
  for (int i = 0; i < 8; i++) {
    challenge[i] = le32(challenge_bytes + i * 4);
    difficulty[i] = be32(difficulty_bytes + i * 4);
  }

  /* Enumerate + pick device by index. */
  cl_platform_id platform;
  cl_device_id devices[MAX_DEVICES];
  char *names[MAX_DEVICES] = {0};
  int device_count = enumerate_devices(&platform, devices, names);
  if (device_count < 0) return 1;
  if (device_index >= device_count) {
    fprintf(stderr, "device_index %d out of range (have %d device(s))\n",
            device_index, device_count);
    for (int i = 0; i < device_count; i++) free(names[i]);
    return 2;
  }
  cl_device_id device = devices[device_index];

  /* Announce which device this process is mining on. */
  printf("{\"type\":\"info\",\"index\":%d,\"device\":", device_index);
  print_json_string(names[device_index]);
  printf(",\"base_nonce\":\"%llu\",\"base_from_arg\":%s}\n",
         (unsigned long long)base, base_from_arg ? "true" : "false");
  fflush(stdout);

  /* Free names — we already used the one we cared about. */
  for (int i = 0; i < device_count; i++) free(names[i]);

  cl_int err;
  cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  CHECK_CL(err, "clCreateContext");
  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
  CHECK_CL(err, "clCreateCommandQueue");
  cl_program program = clCreateProgramWithSource(context, 1, &KERNEL, NULL, &err);
  CHECK_CL(err, "clCreateProgramWithSource");
  err = clBuildProgram(program, 1, &device, "", NULL, NULL);
  if (err != CL_SUCCESS) {
    char log[8192];
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
    fprintf(stderr, "%s\n", log);
    return 1;
  }

  cl_kernel kernel = clCreateKernel(program, "mine", &err);
  CHECK_CL(err, "clCreateKernel");
  cl_mem challenge_buf = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(challenge), challenge, &err);
  CHECK_CL(err, "challenge buffer");
  cl_mem difficulty_buf = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(difficulty), difficulty, &err);
  CHECK_CL(err, "difficulty buffer");
  Result result;
  cl_mem result_buf = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(result), NULL, &err);
  CHECK_CL(err, "result buffer");

  uint64_t total = 0;
  clock_t started = clock();

  for (;;) {
    memset(&result, 0, sizeof(result));
    CHECK_CL(clEnqueueWriteBuffer(queue, result_buf, CL_TRUE, 0, sizeof(result), &result, 0, NULL, NULL), "clear result");
    CHECK_CL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &challenge_buf), "arg0");
    CHECK_CL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &difficulty_buf), "arg1");
    CHECK_CL(clSetKernelArg(kernel, 2, sizeof(uint64_t), &base), "arg2");
    CHECK_CL(clSetKernelArg(kernel, 3, sizeof(cl_mem), &result_buf), "arg3");
    CHECK_CL(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &batch, NULL, 0, NULL, NULL), "enqueue");
    CHECK_CL(clFinish(queue), "finish");
    CHECK_CL(clEnqueueReadBuffer(queue, result_buf, CL_TRUE, 0, sizeof(result), &result, 0, NULL, NULL), "read result");

    total += batch;
    if (result.found) {
      uint64_t nonce = ((uint64_t)result.nonce_hi << 32) | result.nonce_lo;
      printf("{\"type\":\"found\",\"index\":%d,\"nonce\":\"%llu\",\"hash\":\"", device_index, (unsigned long long)nonce);
      print_hash(result.hash);
      printf("\",\"hashes\":\"%llu\"}\n", (unsigned long long)total);
      fflush(stdout);
      return 0;
    }

    double seconds = (double)(clock() - started) / CLOCKS_PER_SEC;
    if (seconds > 0.5) {
      printf("{\"type\":\"progress\",\"index\":%d,\"hashes\":\"%llu\",\"hashrate\":%.0f}\n",
             device_index, (unsigned long long)total, total / seconds);
      fflush(stdout);
      started = clock();
      total = 0;
    }
    base += batch;
  }
}
