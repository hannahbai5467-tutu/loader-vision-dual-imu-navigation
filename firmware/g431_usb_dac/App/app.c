#include "main.h"
#include "app.h"
#include "app_usb.h"
#include "control.h"
#include "control_config.h"
#include "protocol.h"
#include "mcp4728.h"
#include <string.h>

static Control control;
static Protocol protocol;
static uint8_t output_known, was_connected;
static uint32_t last_output, last_retry;

static int output(void)
{
    if (MCP4728_Write4(control.code)) { output_known=1u; return 1; }
    output_known=0u;
    Control_SetFault(&control);
    Protocol_Init(&protocol);
    AppUsb_ClearRx();
    return 0;
}

static void send_bytes(const uint8_t *data,uint32_t size)
{
    if (AppUsb_IsConnected() && !AppUsb_Send(data,size)) {
        /* A stalled host cannot keep motion alive by flooding unacknowledged SETs. */
        Control_Stop(&control);
        (void)output();
        Protocol_Init(&protocol);
        AppUsb_ClearRx();
        AppUsb_ClearTx();
        (void)AppUsb_Send((const uint8_t *)"ERR TX STOP\r\n",13u);
    }
}
static void text(const char *s) { send_bytes((const uint8_t *)s,(uint32_t)strlen(s)); }
static char *number(char *s,uint32_t value)
{
    char reverse[10]; uint32_t n=0;
    do { reverse[n++]=(char)('0'+value%10u); value/=10u; } while(value);
    while(n) *s++=reverse[--n];
    return s;
}
static void status(void)
{
    char line[120],*s=line;
    const char *prefix=control.fault ? "FAULT" : control.armed ? "ARMED" : "DISARMED";
    uint32_t i;
    while(*prefix) *s++=*prefix++;
    prefix=output_known ? " OUTPUT=WRITTEN CODE=" : " OUTPUT=UNKNOWN TARGET_CODE=";
    while(*prefix) *s++=*prefix++;
    for(i=0;i<4u;++i) { if(i) *s++=','; s=number(s,control.code[i]); }
    prefix=" I2C_ERR=";
    while(*prefix) *s++=*prefix++;
    s=number(s,mcp4728_last_error); *s++='\r'; *s++='\n';
    send_bytes((uint8_t *)line,(uint32_t)(s-line));
}
static void binary_reply(uint8_t len)
{
    uint8_t frame[13],sum=0u; uint32_t i; uint16_t value;
    frame[0]=0xAA;frame[1]=0x55;frame[2]=2;frame[3]=len;
    for(i=0;i<(uint32_t)len/2u;++i) {
        value=(uint16_t)control.axis[i];
        frame[4u+2u*i]=(uint8_t)value;
        frame[5u+2u*i]=(uint8_t)(value>>8);
    }
    for(i=2;i<(uint32_t)len+4u;++i) sum^=frame[i];
    frame[len+4u]=sum;
    send_bytes(frame,(uint32_t)len+5u);
}
static void execute(const Command *cmd)
{
    if(cmd->kind==CMD_STATUS) { status(); return; }
    if(cmd->kind==CMD_ERROR) {
        Control_Stop(&control); (void)output(); text("ERR FORMAT STOP\r\n"); return;
    }
    if(cmd->kind==CMD_STOP) {
        Control_Stop(&control);
        text(output() ? "OK STOP\r\n" : "ERR DAC\r\n"); return;
    }
    if(cmd->kind==CMD_ARM) {
        if(!Control_Arm(&control,HAL_GetTick())) { text("ERR DAC FAULT\r\n"); return; }
        text(output() ? "OK ARM\r\n" : "ERR DAC\r\n"); return;
    }
    if(cmd->kind==CMD_SET) {
        if(!Control_Set(&control,cmd->axis,HAL_GetTick())) { text("ERR NOT_ARMED\r\n"); return; }
        if(!output()) { text("ERR DAC\r\n"); return; }
        if(cmd->binary_len) binary_reply(cmd->binary_len); else text("OK SET\r\n");
    }
}

void App_Init(void)
{
    Control_Init(&control);
    Protocol_Init(&protocol);
    was_connected=0u;
    AppBoard_Init();
    HAL_Delay(10u);
    (void)MCP4728_RecoverBus();
    (void)output();
    last_output=last_retry=HAL_GetTick();
}

void App_Poll(void)
{
    uint8_t byte; uint32_t budget,now=HAL_GetTick(); Command cmd;
    int connected=AppUsb_IsConnected();
    if(AppUsb_TakeReset() || (!connected && was_connected)) {
        Control_Stop(&control);
        Protocol_Init(&protocol);
        AppUsb_ClearRx(); AppUsb_ClearTx();
        (void)output();
    }
    was_connected=(uint8_t)connected;
    if(Protocol_Expire(&protocol,now)) {
        Control_Stop(&control); (void)output(); text("ERR PARTIAL STOP\r\n");
    }
    if(Control_Tick(&control,now)) {
        AppUsb_ClearRx(); Protocol_Init(&protocol);
        (void)output(); text("STOP TIMEOUT\r\n");
    }
    if(connected) for(budget=0;budget<64u && AppUsb_Read(&byte);++budget) {
        if(Protocol_Feed(&protocol,byte,HAL_GetTick(),&cmd)) execute(&cmd);
        AppUsb_PollTx();
        if(Control_Tick(&control,HAL_GetTick())) {
            AppUsb_ClearRx(); Protocol_Init(&protocol);
            (void)output(); text("STOP TIMEOUT\r\n"); break;
        }
    }
    now=HAL_GetTick();
    if(control.fault) {
        if((uint32_t)(now-last_retry)>=100u) {
            last_retry=now; (void)MCP4728_RecoverBus();
            if(output()) { Control_Recovered(&control); text("RECOVERED DISARMED\r\n"); }
        }
    } else if((uint32_t)(now-last_output)>=CONTROL_PERIOD_MS) {
        last_output=now;
        if(!output()) text("ERR DAC STOP\r\n");
    }
    AppUsb_PollTx();
    AppBoard_Led(control.armed,control.fault,now);
    AppBoard_FeedWatchdog();
}
