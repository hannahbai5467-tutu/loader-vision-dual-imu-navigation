#include "main.h"
#include "app.h"
#include "mcp4728.h"

void AppBoard_Init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT=0u;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    __HAL_RCC_GPIOC_CLK_ENABLE();
    GPIOC->BSRR=1u<<23;
    GPIOC->MODER=(GPIOC->MODER & ~(3u<<14)) | (1u<<14);
    MCP4728_InitBus();
    /* Keep the watchdog running while the main loop is alive, also in DAC fault. */
    DBGMCU->APB1FZR1 |= DBGMCU_APB1FZR1_DBG_IWDG_STOP;
    IWDG->KR=0xCCCCu;
    IWDG->KR=0x5555u;
    IWDG->PR=6u;
    IWDG->RLR=250u;
    IWDG->KR=0xAAAAu;
}
void AppBoard_FeedWatchdog(void) { IWDG->KR=0xAAAAu; }
void AppBoard_Led(unsigned int armed,unsigned int fault,unsigned int now)
{
    GPIOC->BSRR=fault ? (((now/125u)&1u) ? (1u<<7) : (1u<<23)) :
                         (armed ? (1u<<7) : (1u<<23));
}
