# RTC rate-control probe

`rtc_rate_probe.cc` exercises the public encoder API with a supplied 1280×720,
8-bit 4:2:0 Y4M clip. It repeats complete source frames for 600 inputs at 30 fps,
requests a key every 15 inputs, and changes the budget every 90 inputs through
1M/2.5M/500k/1M/2.5M/300k/1M. `PROBE_BLACK_START=1` replaces the initial second
with neutral black. The in-flight limit is three inputs, as in the SDK adapter.

Build against a shared encoder that includes RTC support, using that build's
headers. For example, from the repository root on macOS or Linux:

```sh
c++ -std=c++17 -O2 -pthread -I Source/API \
  test/api_test/tools/rtc_rate_probe.cc -L /path/to/build/lib \
  -Wl,-rpath,/path/to/build/lib -lsvtav2 -o rtc_rate_probe
PROBE_BLACK_START=1 ./rtc_rate_probe clip-720p.y4m rate.csv rate.ivf
```

The exit status checks complete output count. CSV records output PTS, key flag,
bytes, QP, luma SSE and elapsed time. Inspect bitrate per phase and maximum frame
size, then decode the IVF with a compatible AV2 decoder. Any frame-size bounds
are specific to the input fixture; this is not a hard byte-cap guarantee. The
probe is a manual integration check, separate from the full unit suite.
