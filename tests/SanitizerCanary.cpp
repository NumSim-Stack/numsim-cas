// Overflows a signed int at run time. In a sanitizer build this must stop the
// process with a UBSan report, so that a finding fails the test and the job.
#include <climits>
#include <cstdio>

int main(int argc, char **) {
  int value = INT_MAX;
  value += argc; // argc >= 1: the compiler cannot fold the overflow away
  std::printf("%d\n", value);
  return 0;
}
