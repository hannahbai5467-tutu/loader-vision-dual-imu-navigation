#ifndef TEST_MAIN_H
#define TEST_MAIN_H
#include <stdint.h>
uint32_t HAL_GetTick(void);
void HAL_Delay(uint32_t time);
#define __DMB() ((void)0)
#define __get_PRIMASK() 0u
#define __disable_irq() ((void)0)
#define __set_PRIMASK(x) ((void)(x))
#endif
