#include "stm32g4xx.h"
#include "mcp4728.h"
#include "control.h"
#include "control_config.h"

/* Software I2C on the exact schematic pins, PB8=SCL and PB9=SDA.
 * Both outputs are open-drain. External pull-ups R9/R10 are required.
 * HSI16/DWT delays avoid dependencies on an unverified HSE crystal or PLL.
 */
#define SCL (1u << 8)
#define SDA (1u << 9)
volatile uint32_t mcp4728_last_error;

static void delay_us(uint32_t us)
{
    uint32_t start = DWT->CYCCNT;
    while ((uint32_t)(DWT->CYCCNT - start) < us * 16u) { }
}

static void scl_low(void) { GPIOB->BSRR = SCL << 16; }
static void sda_low(void) { GPIOB->BSRR = SDA << 16; }
static void sda_release(void) { GPIOB->BSRR = SDA; }

static int scl_release(void)
{
    uint32_t start;
    GPIOB->BSRR = SCL;
    start = DWT->CYCCNT;
    while (!(GPIOB->IDR & SCL)) {
        if ((uint32_t)(DWT->CYCCNT - start) >= 16u * 200u) {
            mcp4728_last_error = 1u;
            return 0;
        }
    }
    return 1;
}

static int stop(void)
{
    scl_low(); sda_low(); delay_us(5u);
    if (!scl_release()) { sda_release(); return 0; }
    delay_us(5u); sda_release(); delay_us(5u);
    if (!(GPIOB->IDR & SDA)) { mcp4728_last_error = 2u; return 0; }
    return 1;
}

void MCP4728_InitBus(void)
{
    RCC->AHB2ENR |= RCC_AHB2ENR_GPIOBEN;
    (void)RCC->AHB2ENR;
    GPIOB->BSRR = SCL | SDA; /* Release before enabling output mode. */
    GPIOB->OTYPER |= SCL | SDA;
    GPIOB->PUPDR &= ~((3u << 16) | (3u << 18));
    GPIOB->OSPEEDR &= ~((3u << 16) | (3u << 18));
    GPIOB->MODER = (GPIOB->MODER & ~((3u << 16) | (3u << 18))) |
                    (1u << 16) | (1u << 18);
}

int MCP4728_RecoverBus(void)
{
    uint32_t i;
    sda_release();
    for (i = 0; i < 9u; ++i) {
        scl_low(); delay_us(5u);
        if (!scl_release()) return 0;
        delay_us(5u);
    }
    return stop();
}

static int write_byte(uint8_t byte)
{
    uint32_t i;
    int ack;
    for (i = 0; i < 8u; ++i) {
        scl_low();
        if (byte & 0x80u) sda_release(); else sda_low();
        delay_us(5u);
        if (!scl_release()) return 0;
        delay_us(5u);
        scl_low();
        byte <<= 1;
    }
    sda_release(); delay_us(5u);
    if (!scl_release()) return 0;
    delay_us(5u);
    ack = !(GPIOB->IDR & SDA);
    scl_low(); delay_us(5u);
    if (!ack) mcp4728_last_error = 3u;
    return ack;
}

int MCP4728_Write4(const uint16_t code[4])
{
    uint8_t payload[12];
    uint32_t i;
    if (!Control_BuildPayload(code, payload)) return 0;
    mcp4728_last_error = 0u;
    sda_release();
    if (!scl_release()) return 0;
    delay_us(5u);
    if (!(GPIOB->IDR & SDA)) { mcp4728_last_error = 2u; return 0; }
    sda_low(); delay_us(5u); scl_low();
    if (!write_byte((uint8_t)(DAC_ADDRESS_7BIT << 1))) {
        (void)stop(); return 0;
    }
    for (i = 0; i < sizeof(payload); ++i) {
        if (!write_byte(payload[i])) { (void)stop(); return 0; }
    }
    return stop();
}
