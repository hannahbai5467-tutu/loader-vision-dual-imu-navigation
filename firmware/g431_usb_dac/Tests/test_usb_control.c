#include "main.h"
#include "usb_device.h"
#include "app.h"
#include "app_usb.h"
#include <string.h>

static uint32_t now,checks,failures,failed_line,watchdog_feeds;
static uint8_t hold,fail_dac;
static uint16_t applied[4];
static char sent[8192]; static uint32_t sent_len;
static uint8_t *in_flight; static uint16_t in_flight_len;
static USBD_CDC_HandleTypeDef cdc;
USBD_HandleTypeDef hUsbDeviceFS;
volatile uint32_t mcp4728_last_error;
#define CHECK(x) do {++checks; if(!(x)){++failures;failed_line=__LINE__;}}while(0)
uint32_t HAL_GetTick(void){return now;}
void HAL_Delay(uint32_t time){now+=time;}
void AppBoard_Init(void){}
void AppBoard_FeedWatchdog(void){++watchdog_feeds;}
void AppBoard_Led(unsigned int a,unsigned int b,unsigned int c){(void)a;(void)b;(void)c;}
int MCP4728_RecoverBus(void){return 1;}
int MCP4728_Write4(const uint16_t code[4]){
    if(fail_dac){mcp4728_last_error=3;return 0;}
    memcpy(applied,code,sizeof(applied));mcp4728_last_error=0;return 1;
}
uint8_t CDC_Transmit_FS(uint8_t *data,uint16_t len){
    CHECK(hUsbDeviceFS.pClassData!=0 && hUsbDeviceFS.dev_state==3);
    CHECK(cdc.TxState==0);
    if(sent_len+len<sizeof(sent)){memcpy(sent+sent_len,data,len);sent_len+=len;sent[sent_len]=0;}
    in_flight=data;in_flight_len=len;
    cdc.TxState=hold?1:0;
    return USBD_OK;
}
static void clear_sent(void){sent_len=0;sent[0]=0;}
static void feed(const char *s){
    uint32_t i;
    AppUsb_ReceiveFromISR((const uint8_t *)s,(uint32_t)strlen(s));
    for(i=0;i<10;++i)App_Poll();
}
static void fixture(void){
    fail_dac=hold=0;cdc.TxState=0;
    hUsbDeviceFS.dev_state=3;hUsbDeviceFS.pClassData=&cdc;
    AppUsb_SetActiveFromISR(1);App_Init();App_Poll();clear_sent();
}
static int neutral(void){return applied[0]==1986&&applied[1]==1986&&applied[2]==1986&&applied[3]==1986;}

int main(void){
    uint32_t i;uint8_t full[1024],copy[128];
    volatile uint32_t *report=(volatile uint32_t *)0x20005000;
    fixture();CHECK(neutral());
    feed("SET 1000 1000 1000 1000\n");CHECK(strstr(sent,"ERR NOT_ARMED")!=0);CHECK(neutral());
    clear_sent();feed("STOP\nSTATUS\n");
    CHECK(strstr(sent,"OK STOP\r\n")!=0);
    CHECK(strstr(sent,"DISARMED OUTPUT=WRITTEN CODE=1986,1986,1986,1986 I2C_ERR=0")!=0);
    clear_sent();feed("ARM\nSET 1000 1000 1000 1000\n");
    CHECK(strstr(sent,"OK ARM")&&strstr(sent,"OK SET"));
    CHECK(applied[0]==0&&applied[1]==4095&&applied[2]==4095&&applied[3]==0);
    now+=499;App_Poll();CHECK(!neutral());
    now+=1;App_Poll();CHECK(neutral());CHECK(strstr(sent,"STOP TIMEOUT")!=0);
    clear_sent();feed("SET 1000 0 0 0\n");CHECK(strstr(sent,"ERR NOT_ARMED")!=0);
    feed("ARM\nSET -1000 -1000 -1000 -1000\n");
    CHECK(applied[0]==4095&&applied[1]==0&&applied[2]==0&&applied[3]==4095);
    clear_sent();AppUsb_ResetFromISR();App_Poll();CHECK(neutral());
    feed("SET 1000 0 0 0\n");CHECK(strstr(sent,"ERR NOT_ARMED")!=0);
    fixture();feed("ARM\nSET 500 0 0 0\n");CHECK(!neutral());
    hUsbDeviceFS.dev_state=0;App_Poll();CHECK(neutral());
    hUsbDeviceFS.dev_state=3;feed("SET 1000 0 0 0\n");CHECK(neutral());

    fixture();feed("ARM\n");clear_sent();
    feed("SET 10 ");CHECK(sent_len==0);
    feed("20 30 40\n");CHECK(strstr(sent,"OK SET")!=0);CHECK(!neutral());
    feed("SET 1 2 3");now+=100;App_Poll();CHECK(neutral());
    feed("ARM\nSET 1001 0 0 0\n");CHECK(neutral());
    fixture();feed("ARM\nSET 500 0 0 0\n");
    memset(full,'A',sizeof(full));AppUsb_ReceiveFromISR(full,sizeof(full));App_Poll();CHECK(neutral());
    clear_sent();feed("SET 500 0 0 0\n");CHECK(strstr(sent,"ERR NOT_ARMED")!=0);

    /* Asynchronous TX retains the submitted bytes while USB reports BUSY. */
    fixture();hold=1;
    CHECK(AppUsb_Send((const uint8_t *)"FIRST",5));AppUsb_PollTx();
    CHECK(in_flight_len==5);memcpy(copy,in_flight,5);
    CHECK(AppUsb_Send((const uint8_t *)"SECOND",6));
    for(i=0;i<100;++i)AppUsb_PollTx();
    CHECK(memcmp(in_flight,copy,5)==0);CHECK(strstr(sent,"SECOND")==0);
    cdc.TxState=0;hold=0;AppUsb_PollTx();CHECK(strstr(sent,"SECOND")!=0);
    CHECK(in_flight_len==6);
    /* No class handle: queued TX must not dereference a NULL pointer. */
    CHECK(AppUsb_Send((const uint8_t *)"WAIT",4));
    hUsbDeviceFS.pClassData=0;AppUsb_PollTx();
    CHECK(strstr(sent,"WAIT")==0);
    hUsbDeviceFS.pClassData=&cdc;AppUsb_PollTx();CHECK(strstr(sent,"WAIT")!=0);

    fixture();feed("ARM\nSET 500 0 0 0\n");hold=1;
    for(i=0;i<25;++i)feed("STATUS\n");CHECK(neutral());
    cdc.TxState=0;hold=0;for(i=0;i<20;++i)App_Poll();
    clear_sent();feed("SET 500 0 0 0\n");CHECK(strstr(sent,"ERR NOT_ARMED")!=0);

    fixture();feed("ARM\n");fail_dac=1;feed("SET 500 0 0 0\n");
    CHECK(strstr(sent,"ERR DAC")!=0);
    clear_sent();feed("STATUS\n");CHECK(strstr(sent,"FAULT OUTPUT=UNKNOWN")!=0);
    fail_dac=0;now+=100;App_Poll();CHECK(neutral());
    clear_sent();feed("SET 500 0 0 0\n");CHECK(strstr(sent,"ERR NOT_ARMED")!=0);
    CHECK(watchdog_feeds>100);
    report[1]=checks;report[2]=failures;report[3]=failed_line;report[0]=0x54455354;
    while(1){}
}
