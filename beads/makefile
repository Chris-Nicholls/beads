# Copyright 2019 Emilie Gillet.
# 
# Author: Emilie Gillet (emilie.o.gillet@gmail.com)
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# 
# See http://creativecommons.org/licenses/MIT/ for more information.

# System specifications
F_CRYSTAL      = 8000000L
F_CPU          = 400000000L
SYSCLOCK       = SYSCLK_FREQ_400MHz
FAMILY         = h7xx
# USB            = enabled

APPLICATION_LARGE = TRUE
BOOTLOADER        = beads_bootloader

# Prefered upload command
# UPLOAD_COMMAND  = upload_combo_jtag_erase_first_sector_and_settings
UPLOAD_COMMAND  = upload_combo_jtag_erase_first_sector

# Packages to build
TARGET         = beads
PACKAGES       = beads \
		beads/drivers \
		beads/dsp \
		beads/velvet \
		stmlib/dsp \
		stmlib/utils \
		stmlib/ui \
		stmlib/system
RESOURCES      = beads/resources

# Velvet reverb: Beads platform path, 24 kHz internal rate (the 48 kHz build
# needs 1.36 MiB and does not fit), no DMA prefetch (all buffers are internal).
PROJECT_CONFIGURATION = -DVELVET_REVERB_BEADS=1 -DREVERB_FS_HZ=24000

# Also tested with latest gcc version (8.3.1). Improvement of code size, no
# improvement of CPU use, much longer compile time.
# Homebrew's arm-none-eabi-gcc where it is installed.
TOOLCHAIN_PATH ?= $(if $(wildcard /opt/homebrew/bin/arm-none-eabi-gcc),/opt/homebrew/,/usr/local/arm-4.9/)
OPENOCD_BIN_PATH ?= /usr/local/openocd/0.10.0-13/bin/
OPENOCD_SCRIPT_PATH ?= /usr/local/openocd/0.10.0-13/scripts/
GOLDEN_FIRMWARE = beads/hardware_design/golden_firmware/beads_golden_bootloader_combo.bin

include stmlib/makefile.inc

# The STM32H7 HAL headers use 'register', which C++17 (the default in current
# GCC) rejects. Recipes expand CPPFLAGS lazily, so this overrides the
# stmlib value.
CPPFLAGS = -fno-exceptions -fno-rtti -std=gnu++14

# Rule for building the firmware update file, then decoding it the way the
# bootloader does to check it holds the firmware exactly. The encoder is the
# Python 3 port in tools/qpsk (the submodule's is Python 2, without stm32h7).
WAV_FILE   = build/$(TARGET)/velvet_beads.wav
QPSK_CHECK = build/qpsk_check
HOST_CXX  ?= c++

wav:  $(WAV_FILE)
.PHONY: wav

$(WAV_FILE): $(TARGET_BIN) $(QPSK_CHECK)
	python3 -E tools/qpsk/encode.py \
		-t stm32h7 -k -s 48000 -b 12000 -c 6000 -p 256 \
		-o $@ $(TARGET_BIN)
	$(QPSK_CHECK) $@ $(TARGET_BIN) || (rm -f $@; false)

$(QPSK_CHECK): tools/qpsk/check.cc stm_audio_bootloader/qpsk/demodulator.cc stm_audio_bootloader/qpsk/packet_decoder.cc
	@mkdir -p $(dir $@)
	$(HOST_CXX) -O2 -I. -o $@ $^

# Rule for dumping the settings block
image_settings:
	$(BASE_JTAG_CMD) \
		-c "dump_image beads_settings.bin 0x081e0000 0x020000" \
		$(POSTLUDE)

# Rule for dumping the settings block
erase_settings:
	$(BASE_JTAG_CMD) \
		-c "flash erase_address 0x081e0000 0x20000" \
		$(POSTLUDE)

write_settings: $(COMBO_BIN)
	$(BASE_JTAG_CMD) \
				-c "flash write_image erase beads_settings_ok.bin 0x081e0000" \
				-c "verify_image beads_settings_ok.bin 0x081e0000" \
				$(POSTLUDE)

# Rule for dumping the buffer save block
buffer_image_jtag:
	$(BASE_JTAG_CMD) \
		-c "dump_image beads_buffer.bin 0x08100000 0x0c0000" \
		$(POSTLUDE)

# Rule for dumping a whole image
image_all:
	$(BASE_JTAG_CMD) \
		-c "dump_image beads_full.bin 0x08000000 0x200000" \
		$(POSTLUDE)

upload_combo_jtag_erase_first_sector_and_settings: $(COMBO_BIN)
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase $(COMBO_BIN) 0x08000000" \
				-c "verify_image $(COMBO_BIN) 0x08000000" \
				$(POSTLUDE)

# Factory write
factory_write:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase $(GOLDEN_FIRMWARE) 0x08000000" \
				-c "verify_image $(GOLDEN_FIRMWARE) 0x08000000" \
				$(POSTLUDE)

factory_write_keep_calibration:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase $(GOLDEN_FIRMWARE) 0x08000000" \
				-c "verify_image $(GOLDEN_FIRMWARE) 0x08000000" \
				$(POSTLUDE)

# Factory writes for older golden images
factory_write_batch_1:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_1.bin 0x08000000" \
				-c "verify_image beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_1.bin 0x08000000" \
				$(POSTLUDE)

factory_write_batch_2_aborted:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_aborted.bin 0x08000000" \
				-c "verify_image beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_aborted.bin 0x08000000" \
				$(POSTLUDE)

factory_write_batch_2_candidate:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_candidate.bin 0x08000000" \
				-c "verify_image beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_candidate.bin 0x08000000" \
				$(POSTLUDE)

factory_write_batch_2_candidate_safe:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_candidate_safe.bin 0x08000000" \
				-c "verify_image beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_candidate_safe.bin 0x08000000" \
				$(POSTLUDE)

factory_write_batch_2_candidate_eraser:
	$(BASE_JTAG_CMD) \
				-c "flash erase_address 0x08000000 0x20000" \
				-c "flash erase_address 0x081e0000 0x20000" \
				-c "reset halt" \
				-c "flash write_image erase beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_candidate_eraser.bin 0x08000000" \
				-c "verify_image beads/hardware_design/golden_firmware/beads_golden_bootloader_combo_batch_2_candidate_eraser.bin 0x08000000" \
				$(POSTLUDE)

