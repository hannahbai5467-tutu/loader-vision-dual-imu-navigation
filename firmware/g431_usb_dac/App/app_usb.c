#include "main.h"
#include "usb_device.h"
#include "usbd_cdc_if.h"
#include "app_usb.h"
#include <string.h>
extern USBD_HandleTypeDef hUsbDeviceFS;

#define RX_SIZE 1024u
#define TX_SLOTS 16u
#define TX_SIZE 128u
static uint8_t rx[RX_SIZE];
static volatile uint16_t rx_head, rx_tail;
static volatile uint8_t link_active, reset_needed;
static uint8_t tx[TX_SLOTS][TX_SIZE];
static uint16_t tx_len[TX_SLOTS];
static uint8_t tx_head, tx_tail;
/* Never submit a caller's stack buffer to an asynchronous USB transfer. */
static uint8_t tx_active[TX_SIZE];

void AppUsb_ResetFromISR(void) { reset_needed = 1u; }
void AppUsb_SetActiveFromISR(uint8_t active)
{
    link_active = active;
    reset_needed = 1u;
}

int AppUsb_IsConnected(void)
{
    return link_active && hUsbDeviceFS.dev_state == USBD_STATE_CONFIGURED;
}

void AppUsb_ReceiveFromISR(const uint8_t *data, uint32_t length)
{
    uint32_t i, free_bytes;
    uint16_t next;
    if (reset_needed || !link_active) return;
    free_bytes = (uint32_t)((rx_tail - rx_head - 1u) & (RX_SIZE-1u));
    if (length > free_bytes) { reset_needed = 1u; return; }
    for (i=0; i<length; ++i) {
        next = (uint16_t)((rx_head+1u) & (RX_SIZE-1u));
        rx[rx_head] = data[i];
        __DMB();
        rx_head = next;
    }
}

void AppUsb_ClearRx(void)
{
    uint32_t mask = __get_PRIMASK();
    __disable_irq();
    rx_tail = rx_head;
    __set_PRIMASK(mask);
}

int AppUsb_TakeReset(void)
{
    uint32_t mask = __get_PRIMASK();
    int reset;
    __disable_irq();
    reset = reset_needed;
    if (reset) { rx_tail = rx_head; reset_needed = 0u; }
    __set_PRIMASK(mask);
    return reset;
}

int AppUsb_Read(uint8_t *byte)
{
    if (reset_needed || rx_tail == rx_head) return 0;
    *byte = rx[rx_tail];
    __DMB();
    rx_tail = (uint16_t)((rx_tail+1u)&(RX_SIZE-1u));
    return 1;
}

void AppUsb_ClearTx(void) { tx_tail = tx_head; }

int AppUsb_Send(const uint8_t *data, uint32_t length)
{
    uint8_t next = (uint8_t)((tx_head+1u) % TX_SLOTS);
    if (!AppUsb_IsConnected() || !length || length>TX_SIZE || next==tx_tail) return 0;
    memcpy(tx[tx_head],data,length);
    tx_len[tx_head]=(uint16_t)length;
    tx_head=next;
    return 1;
}

void AppUsb_PollTx(void)
{
    uint32_t mask;
    uint16_t len;
    USBD_CDC_HandleTypeDef *cdc;
    if (tx_tail == tx_head) return;
    /* Prevent deinit/reset from invalidating pClassData between check and use. */
    mask=__get_PRIMASK();
    __disable_irq();
    cdc=(USBD_CDC_HandleTypeDef *)hUsbDeviceFS.pClassData;
    if (AppUsb_IsConnected() && cdc != 0 && cdc->TxState == 0u) {
        len=tx_len[tx_tail];
        memcpy(tx_active,tx[tx_tail],len);
        if (CDC_Transmit_FS(tx_active,len)==USBD_OK)
            tx_tail=(uint8_t)((tx_tail+1u)%TX_SLOTS);
    }
    __set_PRIMASK(mask);
}
