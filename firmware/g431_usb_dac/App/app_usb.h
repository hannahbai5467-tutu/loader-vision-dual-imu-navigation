#ifndef APP_USB_H
#define APP_USB_H
#include <stdint.h>
void AppUsb_ResetFromISR(void);
void AppUsb_SetActiveFromISR(uint8_t active);
void AppUsb_ReceiveFromISR(const uint8_t *data, uint32_t length);
int AppUsb_TakeReset(void);
int AppUsb_IsConnected(void);
int AppUsb_Read(uint8_t *byte);
int AppUsb_Send(const uint8_t *data, uint32_t length);
void AppUsb_PollTx(void);
void AppUsb_ClearRx(void);
void AppUsb_ClearTx(void);
#endif
