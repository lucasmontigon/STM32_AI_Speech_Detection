/*
 * PHASE 4, étape 1 — Enregistreur pour tester le micro MAX9814.
 *
 * Branchement : MAX9814 VDD -> 3V3, GND -> GND, OUT -> A0 (PA0), GAIN -> VDD (40 dB), A/R non branché.
 *
 * Chaîne d'acquisition (sans interruption, accès direct aux registres, RM0390) :
 *   TIM2 déborde 16 000 fois par seconde -> déclenche une conversion de l'ADC1 sur PA0 (12 bits)
 *   -> le DMA2 range chaque résultat dans un tampon de 16 000 échantillons (1 s), sans le CPU.
 *
 * Un enregistrement d'1 s démarre sur la commande 'r' reçue du PC, ou sur un appui du bouton bleu (B1, PC13).
 * LED allumée pendant l'enregistrement. Envoi au PC sur l'UART, en binaire, à 460 800 bauds :
 *     "AUDIO <n>\n"  puis n échantillons uint16 (petit-boutiste, valeur ADC brute 0..4095)
 *     "FIN <somme des échantillons modulo 2^32>\n"
 * La commande 'p' répond "PRET\n" (test de la liaison).
 *
 * PHASE 5 — Enregistrement en continu (collecte de sons pour le fine-tuning) :
 * la commande 'c' affiche "FLUX\n" puis envoie le son sans s'arrêter, jusqu'à la commande 's'.
 * Le DMA tourne en mode circulaire dans 2 x 320 échantillons (2 x 20 ms) ; chaque moitié pleine
 * part en paquet binaire pendant que le DMA remplit l'autre (14 ms d'envoi pour 20 ms de son) :
 *     A5 5A 'D' <numéro u16> <320 échantillons uint16> <somme u16>
 * À l'arrêt :  A5 5A 'E' <nombre de paquets u32> <retards u32>
 * (retards : moitiés envoyées trop tard ; doit rester à 0). Script PC : phase5/collecte.py
 *
 *   make APP=record flash     puis, sur le PC : python ../phase4/record.py test
 */
#include <stdint.h>
#include <stdio.h>

#include "board.h"

#define REG(addr) (*(volatile uint32_t *)(addr))

/* Horloges des périphériques */
#define RCC_AHB1ENR  REG(0x40023830u)
#define RCC_APB1ENR  REG(0x40023840u)
#define RCC_APB2ENR  REG(0x40023844u)
/* GPIO */
#define GPIOA_MODER  REG(0x40020000u)
#define GPIOA_ODR    REG(0x40020014u)
#define GPIOC_IDR    REG(0x40020810u)
/* USART2 */
#define USART2_SR    REG(0x40004400u)
#define USART2_DR    REG(0x40004404u)
#define USART2_BRR   REG(0x40004408u)
/* TIM2 (APB1, horloge des timers = 2 x 45 = 90 MHz) */
#define TIM2_CR1     REG(0x40000000u)
#define TIM2_CR2     REG(0x40000004u)
#define TIM2_EGR     REG(0x40000014u)
#define TIM2_CNT     REG(0x40000024u)
#define TIM2_PSC     REG(0x40000028u)
#define TIM2_ARR     REG(0x4000002Cu)
/* ADC1 (APB2 = 90 MHz) */
#define ADC1_SR      REG(0x40012000u)
#define ADC1_CR1     REG(0x40012004u)
#define ADC1_CR2     REG(0x40012008u)
#define ADC1_SMPR2   REG(0x40012010u)
#define ADC1_SQR1    REG(0x4001202Cu)
#define ADC1_SQR3    REG(0x40012034u)
#define ADC1_DR_ADDR 0x4001204Cu
#define ADC_CCR      REG(0x40012304u)
/* DMA2, flux 0, canal 0 = ADC1 */
#define DMA2_LISR    REG(0x40026400u)
#define DMA2_LIFCR   REG(0x40026408u)
#define DMA2_S0CR    REG(0x40026410u)
#define DMA2_S0NDTR  REG(0x40026414u)
#define DMA2_S0PAR   REG(0x40026418u)
#define DMA2_S0M0AR  REG(0x4002641Cu)

#define SAMPLE_RATE  16000u
#define HOP          320u                   /* paquet du mode continu : 20 ms */
#define N_SAMPLES    16000u                 /* 1 s */
#define TIM_CLK_HZ   90000000u
#define UART_BAUD    460800u

static uint16_t audio[N_SAMPLES];          /* 32 Ko de RAM */

static void led_set(int on)
{
    if (on) GPIOA_ODR |= (1u << 5); else GPIOA_ODR &= ~(1u << 5);
}

static void uart_set_baud(uint32_t baud)
{
    while (!(USART2_SR & (1u << 6))) { }    /* TC : attendre la fin de l'envoi en cours */
    USART2_BRR = (45000000u + baud / 2) / baud;   /* APB1 = 45 MHz, suréchantillonnage x16 */
}

static void uart_write(const uint8_t *p, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        while (!(USART2_SR & (1u << 7))) { }    /* TXE */
        USART2_DR = p[i];
    }
}

static int uart_getc_nowait(void)
{
    if (USART2_SR & (1u << 5)) return (int)(USART2_DR & 0xFFu);   /* RXNE */
    return -1;
}

static void acquisition_init(void)
{
    RCC_AHB1ENR |= (1u << 0) | (1u << 2) | (1u << 22);   /* GPIOA, GPIOC, DMA2 */
    RCC_APB1ENR |= (1u << 0);                            /* TIM2 */
    RCC_APB2ENR |= (1u << 8);                            /* ADC1 */

    GPIOA_MODER |= (3u << (0 * 2));                      /* PA0 en entrée analogique */
    /* PC13 (bouton B1) : entrée par défaut, résistance de tirage déjà sur la carte */

    /* TIM2 : 90 MHz / 5625 = 16 000 Hz exactement ; débordement -> TRGO -> ADC */
    TIM2_PSC = 0;
    TIM2_ARR = TIM_CLK_HZ / SAMPLE_RATE - 1u;            /* 5624 */
    TIM2_CR2 = (2u << 4);                                /* MMS = 010 : TRGO sur débordement */
    TIM2_EGR = 1u;                                       /* charge PSC / ARR */

    /* ADC1 : horloge 90 / 4 = 22,5 MHz, 12 bits, canal 0, 84 cycles d'échantillonnage
       (conversion en 96 cycles = 4,3 µs, bien moins que les 62,5 µs entre deux échantillons) */
    ADC_CCR = (ADC_CCR & ~(3u << 16)) | (1u << 16);      /* ADCPRE = /4 */
    ADC1_CR1 = 0;                                        /* 12 bits, pas de scan */
    ADC1_SMPR2 = (4u << 0);                              /* SMP0 = 100 : 84 cycles */
    ADC1_SQR1 = 0;                                       /* 1 conversion */
    ADC1_SQR3 = 0;                                       /* canal 0 = PA0 */
    ADC1_CR2 = (1u << 28)                                /* EXTEN = 01 : front montant */
             | (6u << 24)                                /* EXTSEL = 0110 : TIM2_TRGO */
             | (1u << 0);                                /* ADON */
}

/* Enregistre N_SAMPLES échantillons à 16 kHz ; retourne 0 si OK */
static int record_one_second(void)
{
    /* DMA2 flux 0 : périphérique -> mémoire, 16 bits, adresse mémoire incrémentée, mode normal */
    DMA2_S0CR = 0;
    while (DMA2_S0CR & 1u) { }
    DMA2_LIFCR = 0x3Du;                                  /* efface les drapeaux du flux 0 */
    DMA2_S0PAR = ADC1_DR_ADDR;
    DMA2_S0M0AR = (uint32_t)audio;
    DMA2_S0NDTR = N_SAMPLES;
    DMA2_S0CR = (0u << 25)                               /* CHSEL = 0 : ADC1 */
              | (1u << 13) | (1u << 11)                  /* MSIZE = PSIZE = 16 bits */
              | (1u << 10)                               /* MINC */
              | (1u << 0);                               /* EN */

    /* ADC : on réarme la demande DMA (et on efface un éventuel débordement) */
    ADC1_CR2 &= ~(1u << 8);
    ADC1_SR = 0;
    ADC1_CR2 |= (1u << 8);                               /* DMA, sans DDS : s'arrête après N échantillons */

    TIM2_CNT = 0;
    TIM2_CR1 = 1u;                                       /* CEN : c'est parti */
    uint32_t t0 = cycles_now();
    while (!(DMA2_LISR & (1u << 5))) {                   /* TCIF0 : tampon plein */
        if (DMA2_LISR & (1u << 3)) { TIM2_CR1 = 0; return -1; }          /* TEIF0 : erreur DMA */
        if (cycles_now() - t0 > 2u * SYSCLK_HZ) { TIM2_CR1 = 0; return -2; }   /* > 2 s : anomalie */
    }
    TIM2_CR1 = 0;
    if (ADC1_SR & (1u << 5)) return -3;                  /* OVR : échantillon perdu */
    return 0;
}

/* Arrête l'acquisition et remet l'ADC / le DMA dans l'état attendu par record_one_second() */
static void acquisition_stop(void)
{
    TIM2_CR1 = 0;
    DMA2_S0CR = 0;
    while (DMA2_S0CR & 1u) { }
    ADC1_CR2 &= ~((1u << 8) | (1u << 9));               /* ni DMA ni DDS */
    ADC1_SR = 0;
    DMA2_LIFCR = 0x3Du;
}

/* Mode continu : envoie le son par paquets de 20 ms jusqu'à la commande 's' */
static void stream_continuous(void)
{
    const uint32_t HT = (1u << 4), TC = (1u << 5);      /* HTIF0, TCIF0 */

    printf("FLUX\n");
    uart_set_baud(UART_BAUD);                            /* attend la fin de "FLUX" */

    /* DMA2 flux 0 : circulaire sur 2 x 320 échantillons (au début du tampon audio[]) */
    DMA2_S0CR = 0;
    while (DMA2_S0CR & 1u) { }
    DMA2_LIFCR = 0x3Du;
    DMA2_S0PAR = ADC1_DR_ADDR;
    DMA2_S0M0AR = (uint32_t)audio;
    DMA2_S0NDTR = 2u * HOP;
    DMA2_S0CR = (1u << 13) | (1u << 11) | (1u << 10)   /* 16 bits, MINC */
              | (1u << 8)                              /* CIRC */
              | (1u << 0);                             /* EN */
    ADC1_CR2 &= ~((1u << 8) | (1u << 9));
    ADC1_SR = 0;
    ADC1_CR2 |= (1u << 9) | (1u << 8);                   /* DMA + DDS : demandes continues */
    TIM2_CNT = 0;
    TIM2_CR1 = 1u;
    led_set(1);

    uint16_t seq = 0;
    uint32_t packets = 0, late = 0;
    for (;;) {
        if (uart_getc_nowait() == 's') break;
        uint32_t isr = DMA2_LISR;
        if (!(isr & (HT | TC))) continue;
        if ((isr & HT) && (isr & TC)) late++;            /* les deux moitiés pleines : retard */
        int half;
        if (isr & HT) { DMA2_LIFCR = HT; half = 0; }
        else          { DMA2_LIFCR = TC; half = 1; }
        if (ADC1_SR & (1u << 5)) { late++; break; }      /* débordement de l'ADC : le DMA s'est arrêté */
        __asm volatile("" ::: "memory");                 /* relire le tampon écrit par le DMA */

        const uint16_t *p = &audio[half * HOP];
        uint16_t sum = 0;
        for (uint32_t i = 0; i < HOP; i++) sum += p[i];
        uint8_t head[5] = {0xA5, 0x5A, 'D', (uint8_t)(seq & 0xFF), (uint8_t)(seq >> 8)};
        uint8_t tail[2] = {(uint8_t)(sum & 0xFF), (uint8_t)(sum >> 8)};
        uart_write(head, 5);
        uart_write((const uint8_t *)p, HOP * 2u);
        uart_write(tail, 2);
        seq++;
        packets++;
    }

    acquisition_stop();
    led_set(0);
    uint8_t end[11] = {0xA5, 0x5A, 'E',
                       (uint8_t)packets, (uint8_t)(packets >> 8), (uint8_t)(packets >> 16), (uint8_t)(packets >> 24),
                       (uint8_t)late, (uint8_t)(late >> 8), (uint8_t)(late >> 16), (uint8_t)(late >> 24)};
    uart_write(end, sizeof end);
}

static void send_audio(void)
{
    char line[48];
    uint32_t sum = 0;
    for (uint32_t i = 0; i < N_SAMPLES; i++) sum += audio[i];
    int n = snprintf(line, sizeof line, "AUDIO %lu\n", (unsigned long)N_SAMPLES);
    uart_write((const uint8_t *)line, (uint32_t)n);
    uart_write((const uint8_t *)audio, N_SAMPLES * 2u);  /* Cortex-M4 : petit-boutiste */
    n = snprintf(line, sizeof line, "FIN %lu\n", (unsigned long)sum);
    uart_write((const uint8_t *)line, (uint32_t)n);
}

int main(void)
{
    board_init();
    acquisition_init();
    uart_set_baud(UART_BAUD);
    printf("\n=== ENREGISTREUR MAX9814 : 1 s a %lu Hz sur PA0 ===\n", (unsigned long)SAMPLE_RATE);
    printf("commande 'r' ou bouton bleu : enregistrer 1 s ; 'c' / 's' : continu ; 'p' : test de la liaison\n");

    int button_prev = 1;
    for (;;) {
        int c = uart_getc_nowait();
        int button = (GPIOC_IDR >> 13) & 1u;             /* 0 = appuyé */
        int pressed = (button_prev == 1 && button == 0);
        button_prev = button;

        if (c == 'p') {
            printf("PRET\n");
        } else if (c == 'c') {
            stream_continuous();
        } else if (c == 'r' || pressed) {
            led_set(1);
            int err = record_one_second();
            led_set(0);
            if (err) printf("ERREUR acquisition %d\n", err);
            else send_audio();
            if (pressed) delay_ms(300);                  /* anti-rebond */
        }
    }
}
