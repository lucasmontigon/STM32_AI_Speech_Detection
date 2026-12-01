/* Fonctions bas niveau de la NUCLEO-F446RE (accès direct aux registres, sans HAL) */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SYSCLK_HZ 180000000u

void     board_init(void);            /* horloge 180 MHz, LED, UART, SysTick, compteur de cycles */
void     uart_puts(const char *s);    /* envoie une chaîne sur le port série (/dev/ttyACM0, 115200) */
void     led_toggle(void);
void     delay_ms(uint32_t ms);
uint32_t cycles_now(void);            /* compteur de cycles DWT (1 cycle = 1/180 µs) */

#ifdef __cplusplus
}
#endif
