#include "control.h"
#include "control_config.h"

#if DAC_VDD_MV == 0 || DAC_CENTER_MV > DAC_HIGH_MV || DAC_LOW_MV > DAC_CENTER_MV || DAC_HIGH_MV > DAC_VDD_MV
#error Invalid DAC voltage configuration
#endif

uint16_t Control_MillivoltsToCode(uint32_t mv)
{
    uint32_t code;
    if (mv > DAC_VDD_MV) mv = DAC_VDD_MV;
    code = (mv * 4096u + DAC_VDD_MV / 2u) / DAC_VDD_MV;
    return (uint16_t)(code > 4095u ? 4095u : code);
}

static void map(Control *c)
{
    static const uint8_t positive_high[4] = {
        DRIVE_POSITIVE_HIGH, STEER_POSITIVE_HIGH,
        LIFT_POSITIVE_HIGH, BUCKET_POSITIVE_HIGH
    };
    uint32_t i, mv;
    int32_t value;
    for (i = 0; i < 4u; ++i) {
        value = positive_high[i] ? c->axis[i] : -(int32_t)c->axis[i];
        if (value >= 0) {
            mv = DAC_CENTER_MV + ((DAC_HIGH_MV - DAC_CENTER_MV) * (uint32_t)value + 500u) / 1000u;
        } else {
            mv = DAC_CENTER_MV - ((DAC_CENTER_MV - DAC_LOW_MV) * (uint32_t)(-value) + 500u) / 1000u;
        }
        c->code[i] = Control_MillivoltsToCode(mv);
    }
}

void Control_Stop(Control *c)
{
    uint32_t i;
    c->armed = 0u;
    for (i = 0; i < 4u; ++i) c->axis[i] = 0;
    map(c);
}

void Control_Init(Control *c)
{
    c->fault = 0u;
    c->last_command_ms = 0u;
    Control_Stop(c);
}

int Control_Arm(Control *c, uint32_t now)
{
    Control_Stop(c); /* Repeated ARM never extends a non-neutral command. */
    if (c->fault) return 0;
    c->armed = 1u;
    c->last_command_ms = now;
    return 1;
}

int Control_Set(Control *c, const int16_t axis[4], uint32_t now)
{
    uint32_t i;
    if (!c->armed || c->fault) return 0;
    for (i = 0; i < 4u; ++i) {
        if (axis[i] < -1000 || axis[i] > 1000) return 0;
    }
    for (i = 0; i < 4u; ++i) c->axis[i] = axis[i];
    c->last_command_ms = now;
    map(c);
    return 1;
}

int Control_Tick(Control *c, uint32_t now)
{
    if (c->armed && (uint32_t)(now - c->last_command_ms) >= COMMAND_TIMEOUT_MS) {
        Control_Stop(c);
        return 1;
    }
    return 0;
}

void Control_SetFault(Control *c)
{
    Control_Stop(c);
    c->fault = 1u;
}

void Control_Recovered(Control *c)
{
    Control_Stop(c);
    c->fault = 0u; /* Explicit ARM is still required after bus recovery. */
}

int Control_BuildPayload(const uint16_t code[4], uint8_t out[12])
{
    uint32_t i;
    for (i = 0; i < 4u; ++i) if (code[i] > 4095u) return 0;
    for (i = 0; i < 4u; ++i) {
        out[3u*i] = (uint8_t)(0x40u | (i << 1));
        out[3u*i+1u] = (uint8_t)(code[i] >> 8); /* VREF=VDD, PD=00, GX=0 */
        out[3u*i+2u] = (uint8_t)code[i];
    }
    return 1;
}
