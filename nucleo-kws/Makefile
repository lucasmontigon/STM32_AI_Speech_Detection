# Inférence KWS int8 sur NUCLEO-F446RE avec TensorFlow Lite Micro + CMSIS-NN
#
#   ./setup_tflm.sh   (une seule fois) génère le dossier tflm/
#   make              compile (la première fois : TFLM entier, quelques minutes)
#   make flash        flashe avec st-flash
#   make serial       affiche les résultats (quitter : Ctrl+A puis K)
#   make size         taille flash / RAM
#   make clean        efface build/ (garde la bibliothèque TFLM compilée : make distclean)
#
# Deux programmes :
#   make              (APP=model) test du réseau sur 20 vecteurs MFCC calculés sur PC (phases 1 et 2)
#   make APP=audio    (phase 3) audio brut -> MFCC sur la carte -> réseau, sur les clips de
#                     generated/audio_clips.h ; prérequis : ./setup_cmsis_dsp.sh et phase3/gen_mfcc_data.py
#                     ex. : make APP=audio flash  puis  make serial
#   make APP=record   (phase 4, étape 1) enregistreur pour tester le micro MAX9814 sur PA0 ;
#                     ex. : make APP=record flash  puis  python ../phase4/record.py test
#   make APP=stream   (phase 4, étape 2) détection en temps réel : ADC+DMA circulaire, MFCC,
#                     inférence, lissage, seuil ; ex. : make APP=stream flash  puis  make serial

APP     ?= model
TARGET   = $(if $(filter audio,$(APP)),kws_audio,$(if $(filter record,$(APP)),kws_record,$(if $(filter stream,$(APP)),kws_stream,kws_test)))
DSP      = cmsis_dsp
# En-têtes CMSIS-Core complets pour CMSIS-DSP (setup_cmsis_dsp.sh) : la copie de tflm/ est incomplète
DSP_CORE = cmsis_core/Include
BUILD    = build
TFLM     = tflm
LDSCRIPT = stm32f446re.ld
PORT    ?= /dev/ttyACM0
PREFIX  ?= arm-none-eabi-

CC      = $(PREFIX)gcc
CXX     = $(PREFIX)g++
AR      = $(PREFIX)ar
OBJCOPY = $(PREFIX)objcopy
SIZE    = $(PREFIX)size

CPU   = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
# Mêmes options que le Makefile officiel de TFLM pour la cible cortex_m_generic
DEFS  = -DTF_LITE_MCU_DEBUG_LOG -DTFLM_REMOVE_VIRTUAL_DELETE -DTF_LITE_DISABLE_X86_NEON \
        -DFLATBUFFERS_LOCALE_INDEPENDENT=0 -DFLATBUFFERS_PREFER_PRINTF=1 \
        -DCPU_M4=1 -DARMCM4 -DCMSIS_NN \
        -fsigned-char
INCS  = -I. -I$(TFLM) \
        -I$(TFLM)/third_party/flatbuffers/include \
        -I$(TFLM)/third_party/gemmlowp \
        -I$(TFLM)/third_party/ruy \
        -I$(TFLM)/third_party/kissfft \
        -I$(TFLM)/third_party/cmsis_nn \
        -I$(TFLM)/third_party/cmsis_nn/Include \
        -I$(TFLM)/third_party/cmsis \
        -I$(TFLM)/third_party/cmsis/CMSIS/Core/Include \
        -I$(TFLM)/third_party/cmsis/Cortex_DFP/Device/ARMCM4/Include \
        -I$(DSP)/Include -I$(DSP)/PrivateInclude
COMMON   = $(CPU) $(DEFS) $(INCS) -O2 -g -ffunction-sections -fdata-sections
CFLAGS   = $(COMMON) -std=c11
CXXFLAGS = $(COMMON) -std=c++17 -fno-rtti -fno-exceptions -fno-threadsafe-statics \
           -fno-unwind-tables -fno-use-cxa-atexit
LDFLAGS  = $(CPU) -T$(LDSCRIPT) -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map \
           --specs=nano.specs --specs=nosys.specs

# --- Bibliothèque TFLM : tous les fichiers sources du dossier tflm/ -> libtflm.a
TFLM_SRCS := $(shell [ -d $(TFLM) ] && find $(TFLM) \( -name '*.cc' -o -name '*.c' \) \
               -not -path '*/examples/*' -not -name '*_test.cc' \
               -not -path '*/cortex_m_generic/micro_time.cc')
# micro_time.cc est remplacé par notre propre version (main.cc), basée sur board.c
TFLM_OBJS := $(patsubst %,$(BUILD)/lib/%.o,$(TFLM_SRCS))
TFLM_LIB  := $(BUILD)/libtflm.a

# --- CMSIS-DSP (phases 3 et 4) : seulement ce qu'il faut pour la FFT réelle de 1024 points
DSP_SRCS = $(DSP)/Source/TransformFunctions/arm_rfft_fast_f32.c \
           $(DSP)/Source/TransformFunctions/arm_rfft_fast_init_f32.c \
           $(DSP)/Source/TransformFunctions/arm_cfft_f32.c \
           $(DSP)/Source/TransformFunctions/arm_cfft_init_f32.c \
           $(DSP)/Source/TransformFunctions/arm_cfft_radix8_f32.c \
           $(DSP)/Source/TransformFunctions/arm_bitreversal2.c \
           $(DSP)/Source/CommonTables/arm_common_tables.c \
           $(DSP)/Source/CommonTables/arm_const_structs.c

# --- Application
ifeq ($(APP),audio)
APP_SRCS = startup.c board.c main_audio.cc mfcc.c generated/model_data.cc $(DSP_SRCS)
else ifeq ($(APP),record)
APP_SRCS = startup.c board.c main_record.c
else ifeq ($(APP),stream)
APP_SRCS = startup.c board.c main_stream.cc mfcc.c generated/model_data.cc $(DSP_SRCS)
else
APP_SRCS = startup.c board.c main.cc generated/model_data.cc
endif
APP_OBJS = $(patsubst %,$(BUILD)/app/%.o,$(APP_SRCS))

all: check $(BUILD)/$(TARGET).bin size

check:
	@[ -d $(TFLM) ] || { echo "Dossier $(TFLM)/ absent : lance d'abord ./setup_tflm.sh"; exit 1; }
	@[ -f generated/model_data.cc ] || { echo "generated/ absent : lance export_to_c.py"; exit 1; }
ifeq ($(APP),audio)
	@[ -d $(DSP)/Source ] && [ -d $(DSP_CORE)/m-profile ] || { echo "CMSIS-DSP incomplet : lance ./setup_cmsis_dsp.sh"; exit 1; }
	@[ -f generated/audio_clips.h ] || { echo "generated/audio_clips.h absent : lance phase3/gen_mfcc_data.py"; exit 1; }
endif
ifeq ($(APP),stream)
	@[ -d $(DSP)/Source ] && [ -d $(DSP_CORE)/m-profile ] || { echo "CMSIS-DSP incomplet : lance ./setup_cmsis_dsp.sh"; exit 1; }
endif

$(BUILD)/lib/%.cc.o: %.cc
	@mkdir -p $(dir $@)
	@echo "  CXX  $<"
	@$(CXX) $(CXXFLAGS) -w -c $< -o $@

$(BUILD)/lib/%.c.o: %.c
	@mkdir -p $(dir $@)
	@echo "  CC   $<"
	@$(CC) $(CFLAGS) -w -c $< -o $@

$(TFLM_LIB): $(TFLM_OBJS)
	@echo "  AR   $@"
	@$(AR) rcs $@ $^

# CMSIS-DSP et mfcc.c : -I$(DSP_CORE) en premier, pour prendre les en-têtes CMSIS-Core complets
$(BUILD)/app/$(DSP)/%.c.o: $(DSP)/%.c
	@mkdir -p $(dir $@)
	@echo "  CC   $<"
	@$(CC) -I$(DSP_CORE) $(CFLAGS) -w -c $< -o $@

$(BUILD)/app/mfcc.c.o: mfcc.c mfcc.h generated/mfcc_tables.h
	@mkdir -p $(dir $@)
	$(CC) -I$(DSP_CORE) $(CFLAGS) -Wall -c $< -o $@

$(BUILD)/app/%.c.o: %.c board.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -c $< -o $@

$(BUILD)/app/main_audio.cc.o: main_audio.cc board.h mfcc.h generated/audio_clips.h generated/mfcc_tables.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Wall -c $< -o $@

$(BUILD)/app/main_stream.cc.o: main_stream.cc board.h mfcc.h generated/mfcc_tables.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Wall -c $< -o $@

$(BUILD)/app/%.cc.o: %.cc board.h generated/test_vectors.h generated/layer_info.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Wall -c $< -o $@

$(BUILD)/$(TARGET).elf: $(APP_OBJS) $(TFLM_LIB) $(LDSCRIPT)
	$(CXX) $(APP_OBJS) $(TFLM_LIB) $(LDFLAGS) -lm -o $@

$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@

size: $(BUILD)/$(TARGET).elf
	@$(SIZE) $<
	@echo "(flash = text + data ; RAM = data + bss)"

flash: all
	st-flash --reset write $(BUILD)/$(TARGET).bin 0x08000000

serial:
	screen $(PORT) 115200

clean:
	rm -rf $(BUILD)/app $(BUILD)/$(TARGET).*

distclean:
	rm -rf $(BUILD)

.PHONY: all check size flash serial clean distclean
