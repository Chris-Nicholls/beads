// Decodes an update WAV the way beads/bootloader/bootloader.cc does and
// compares the reassembled flash image with the firmware .bin.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "stm_audio_bootloader/qpsk/demodulator.h"
#include "stm_audio_bootloader/qpsk/packet_decoder.h"
using namespace stm_audio_bootloader;

int main(int argc, char **argv) {
  FILE *w = fopen(argv[1], "rb"); fseek(w, 0, SEEK_END); long n = ftell(w); fseek(w, 44, SEEK_SET);
  std::vector<int16_t> s((n - 44) / 2); fread(s.data(), 2, s.size(), w); fclose(w);
  FILE *b = fopen(argv[2], "rb"); fseek(b, 0, SEEK_END); long bn = ftell(b); fseek(b, 0, SEEK_SET);
  std::vector<uint8_t> bin(bn); fread(bin.data(), 1, bn, b); fclose(b);

  static Demodulator demod; static PacketDecoder decoder;
  const double kSampleRate = 48000.0, kModulationRate = 6000.0, kBitRate = 12000.0;
  decoder.Init(20000, true);
  demod.Init(kModulationRate / kSampleRate * 4294967296.0, kSampleRate / kModulationRate, 2.0 * kSampleRate / kBitRate);
  demod.SyncCarrier(true); decoder.Reset();
  const uint32_t kBlock = 0x10000, kPerBlock = kBlock / kPacketSize;
  std::vector<uint8_t> image, rx(kBlock);
  uint32_t packet_index = 0; bool done = false, error = false; int blocks = 0;
  for (size_t i = 0; i < s.size() && !done && !error; i += 12) {
    for (size_t k = i; k < i + 12 && k < s.size(); ++k) demod.PushSample(2048 + (s[k] >> 4));
    if (demod.state() == DEMODULATOR_STATE_OVERFLOW) { printf("overflow at %.2f s\n", i / 48000.0); error = true; break; }
    demod.ProcessAtLeast(32);
    while (demod.available() && !error && !done) {
      switch (decoder.ProcessSymbol(demod.NextSymbol())) {
        case PACKET_DECODER_STATE_OK:
          memcpy(&rx[(packet_index % kPerBlock) * kPacketSize], decoder.packet_data(), kPacketSize);
          ++packet_index;
          if (packet_index % kPerBlock == 0) {
            image.insert(image.end(), rx.begin(), rx.end()); ++blocks;
            decoder.Reset(); demod.SyncCarrier(false);
          } else { decoder.Reset(); demod.SyncDecision(); }
          break;
        case PACKET_DECODER_STATE_ERROR_SYNC: printf("sync error at %.2f s\n", i / 48000.0); error = true; break;
        case PACKET_DECODER_STATE_ERROR_CRC: printf("CRC error at %.2f s\n", i / 48000.0); error = true; break;
        case PACKET_DECODER_STATE_END_OF_TRANSMISSION: done = true; break;
        default: break;
      }
    }
  }
  printf("end of transmission: %s, blocks written: %d, packets: %u\n", done ? "yes" : "no", blocks, packet_index);
  bool same = image.size() >= bin.size() && memcmp(image.data(), bin.data(), bin.size()) == 0;
  bool pad = true; for (size_t k = bin.size(); k < image.size(); ++k) if (image[k] != 0xff) pad = false;
  printf("image %zu bytes vs bin %ld: firmware %s, padding %s\n", image.size(), bn, same ? "IDENTICAL" : "DIFFERS", pad ? "all 0xFF" : "not 0xFF");
  return (done && same && pad && !error) ? 0 : 1;
}
