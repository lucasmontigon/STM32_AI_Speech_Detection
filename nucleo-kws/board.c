/*
 * NUCLEO-F446RE : horloge, LED, UART, SysTick et compteur de cycles.
 * Accès direct aux registres (manuel de référence RM0390).
 *
 * Horloge : HSI 16 MHz -> PLL -> 180 MHz (avec "over-drive", obligatoire au-delà de 168 MHz)
 *   PLLM = 8, PLLN = 180, PLLP = 2 : 16 / 8 * 180 / 2 = 180 MHz
 *   AHB = 180 MHz, APB1 = 45 MHz (/4), APB2 = 90 MHz (/2)
 *   Flash : 5 cycles d'attente + caches et prefetch activés
 */
#include "board.h"
#include <stdio.h>

#define REG(addr) (*(volatile uint32_t *)(addr))

/* RCC */
#define RCC_BASE     0x40023800u
#define RCC_CR       REG(RCC_BASE + 0x00)
#define RCC_PLLCFGR  REG(RCC_BASE + 0x04)
#define RCC_CFGR     REG(RCC_BASE + 0x08)
#define RCC_AHB1ENR  REG(RCC_BASE + 0x30)
#define RCC_APB1ENR  REG(RCC_BASE + 0x40)
/* PWR */
#define PWR_CR       REG(0x40007000u)
#define PWR_CSR      REG(0x40007004u)
/* FLASH */
#define FLASH_ACR    REG(0x40023C00u)
/* GPIOA */
#define GPIOA_MODER  REG(0x40020000u)
#define GPIOA_ODR    REG(0x40020014u)
#define GPIOA_AFRL   REG(0x40020020u)
/* USART2 (APB1) */
#define USART2_SR    REG(0x40004400u)
#define USART2_DR    REG(0x40004404u)
#define USART2_BRR   REG(0x40004408u)
#define USART2_CR1   REG(0x4000440Cu)
/* SysTick */
#define SYST_CSR     REG(0xE000E010u)
#define SYST_RVR     REG(0xE000E014u)
#define SYST_CVR     REG(0xE000E018u)
/* DWT (compteur de cycles) */
#define DEMCR        REG(0xE000EDFCu)
#define DWT_CTRL     REG(0xE0001000u)
#define DWT_CYCCNT   REG(0xE0001004u)

static volatile uint32_t ms_ticks;
void SysTick_Handler(void) { ms_ticks++; }

static void clock_init_180mhz(void)
{
    /* 1. Régulateur en mode "scale 1" (nécessaire pour les hautes fréquences) */
    RCC_APB1ENR |= (1u << 28);                      /* horloge du bloc PWR */
    PWR_CR = (PWR_CR & ~(3u << 14)) | (3u << 14);   /* VOS = 11 */

    /* 2. PLL : source HSI, M = 8, N = 180, P = 2, Q = 4, R = 2 */
    RCC_PLLCFGR = (8u << 0) | (180u << 6) | (0u << 16) | (0u << 22) | (4u << 24) | (2u << 28);
    RCC_CR |= (1u << 24);                           /* PLLON */
    while (!(RCC_CR & (1u << 25))) { }              /* PLLRDY */

    /* 3. Over-drive (obligatoire pour 180 MHz) */
    PWR_CR |= (1u << 16);                           /* ODEN */
    while (!(PWR_CSR & (1u << 16))) { }             /* ODRDY */
    PWR_CR |= (1u << 17);                           /* ODSWEN */
    while (!(PWR_CSR & (1u << 17))) { }             /* ODSWRDY */

    /* 4. Flash : 5 cycles d'attente + prefetch + caches instructions/données */
    FLASH_ACR = (5u << 0) | (1u << 8) | (1u << 9) | (1u << 10);
    while ((FLASH_ACR & 0xFu) != 5u) { }

    /* 5. Diviseurs de bus, puis bascule de l'horloge système sur la PLL */
    RCC_CFGR = (RCC_CFGR & ~((0xFu << 4) | (7u << 10) | (7u << 13)))
             | (0u << 4)      /* AHB  /1 */
             | (5u << 10)     /* APB1 /4 -> 45 MHz */
             | (4u << 13);    /* APB2 /2 -> 90 MHz */
    RCC_CFGR = (RCC_CFGR & ~3u) | 2u;               /* SW = PLL */
    while (((RCC_CFGR >> 2) & 3u) != 2u) { }        /* SWS = PLL */
}

static void gpio_uart_init(void)
{
    RCC_AHB1ENR |= (1u << 0);                       /* GPIOA */

    GPIOA_MODER = (GPIOA_MODER & ~(3u << (5 * 2))) | (1u << (5 * 2));   /* PA5 = LD2, sortie */

    /* PA2 / PA3 en fonction alternée AF7 (USART2) */
    GPIOA_MODER = (GPIOA_MODER & ~((3u << (2 * 2)) | (3u << (3 * 2))))
                | (2u << (2 * 2)) | (2u << (3 * 2));
    GPIOA_AFRL  = (GPIOA_AFRL & ~((0xFu << (2 * 4)) | (0xFu << (3 * 4))))
                | (7u << (2 * 4)) | (7u << (3 * 4));

    RCC_APB1ENR |= (1u << 17);                      /* USART2 */
    USART2_BRR = 391;                               /* 45 MHz / 115200 = 390,6 -> 391 */
    USART2_CR1 = (1u << 13) | (1u << 3) | (1u << 2);  /* UE, TE, RE */
}

void board_init(void)
{
    clock_init_180mhz();
    gpio_uart_init();

    SYST_RVR = SYSCLK_HZ / 1000u - 1u;              /* interruption toutes les 1 ms */
    SYST_CVR = 0;
    SYST_CSR = 7u;

    DEMCR |= (1u << 24);                            /* TRCENA : active le bloc DWT */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;                                 /* CYCCNTENA */
}

static void uart_putc(char c)
{
    while (!(USART2_SR & (1u << 7))) { }            /* TXE */
    USART2_DR = (uint32_t)c;
}

void uart_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') uart_putc('\r');
        uart_putc(*s++);
    }
}

/* printf -> UART */
int _write(int fd, const char *buf, int len)
{
    (void)fd;
    for (int i = 0; i < len; i++) {
        if (buf[i] == '\n') uart_putc('\r');
        uart_putc(buf[i]);
    }
    return len;
}

void led_toggle(void) { GPIOA_ODR ^= (1u << 5); }

void delay_ms(uint32_t ms)
{
    uint32_t start = ms_ticks;
    while ((ms_ticks - start) < ms) { }
}

uint32_t cycles_now(void) { return DWT_CYCCNT; }
