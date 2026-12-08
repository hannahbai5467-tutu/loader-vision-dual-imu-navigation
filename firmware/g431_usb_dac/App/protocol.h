#ifndef PROTOCOL_H
#define PROTOCOL_H
#include <stdint.h>

enum { CMD_NONE, CMD_ARM, CMD_SET, CMD_STOP, CMD_STATUS, CMD_ERROR };
typedef struct {
    uint8_t kind;
    uint8_t binary_len; /* 0=text, 4=legacy two-axis, 8=four-axis */
    int16_t axis[4];
} Command;
typedef struct {
    char line[80];
    uint8_t used, discard;
    uint8_t bin[13], bin_used, bin_total;
    uint32_t last_byte_ms;
} Protocol;

void Protocol_Init(Protocol *p);
int Protocol_Expire(Protocol *p, uint32_t now);
int Protocol_Feed(Protocol *p, uint8_t byte, uint32_t now, Command *cmd);
#endif
