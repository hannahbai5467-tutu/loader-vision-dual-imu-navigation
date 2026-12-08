#ifndef CONTROL_H
#define CONTROL_H
#include <stdint.h>

typedef struct {
    int16_t axis[4]; /* drive, steer, lift, bucket = DAC A, B, C, D */
    uint16_t code[4];
    uint32_t last_command_ms;
    uint8_t armed;
    uint8_t fault;
} Control;

void Control_Init(Control *c);
void Control_Stop(Control *c);
int Control_Arm(Control *c, uint32_t now);
int Control_Set(Control *c, const int16_t axis[4], uint32_t now);
int Control_Tick(Control *c, uint32_t now);
void Control_SetFault(Control *c);
void Control_Recovered(Control *c);
uint16_t Control_MillivoltsToCode(uint32_t mv);
int Control_BuildPayload(const uint16_t code[4], uint8_t out[12]);
#endif
