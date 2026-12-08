#ifndef MCP4728_H
#define MCP4728_H
#include <stdint.h>
void MCP4728_InitBus(void);
int MCP4728_RecoverBus(void);
int MCP4728_Write4(const uint16_t code[4]);
extern volatile uint32_t mcp4728_last_error; /* 0=OK,1=SCL,2=SDA,3=NACK */
#endif
