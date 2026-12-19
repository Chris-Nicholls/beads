# Runs the Python 3 port of the upstream QPSK encoder (stm-audio-bootloader
# b376bd6, which has the stm32h7 target the stm_audio_bootloader submodule's
# Python 2 encoder lacks). Usage: python3 -E encode.py <encoder args>
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stm_audio_bootloader.qpsk import encoder
sys.argv = ['encoder'] + sys.argv[1:]
encoder.main()
