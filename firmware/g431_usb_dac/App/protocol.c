#include "protocol.h"
#include "control_config.h"
#include <string.h>

void Protocol_Init(Protocol *p)
{
    memset(p, 0, sizeof(*p));
}

int Protocol_Expire(Protocol *p, uint32_t now)
{
    if ((p->used || p->bin_used || p->discard) &&
        (uint32_t)(now - p->last_byte_ms) >= RX_PARTIAL_TIMEOUT_MS) {
        Protocol_Init(p);
        return 1;
    }
    return 0;
}

static int parse_integer(const char **cursor, int16_t *out)
{
    const char *s = *cursor;
    uint32_t value = 0u;
    int sign = 1;
    while (*s == ' ') ++s;
    if (*s == '-' || *s == '+') { if (*s == '-') sign = -1; ++s; }
    if (*s < '0' || *s > '9') return 0;
    while (*s >= '0' && *s <= '9') {
        value = value * 10u + (uint32_t)(*s++ - '0');
        if (value > 1000u) return 0; /* Bound before any possible overflow. */
    }
    if (*s != ' ' && *s != '\0') return 0;
    *out = (int16_t)((int32_t)value * sign);
    *cursor = s;
    return 1;
}

static void parse_line(char *s, Command *cmd)
{
    const char *cursor;
    uint32_t i;
    size_t n;
    while (*s == ' ') ++s;
    n = strlen(s);
    while (n && s[n-1u] == ' ') s[--n] = '\0';
    if (!strcmp(s, "ARM")) cmd->kind = CMD_ARM;
    else if (!strcmp(s, "STOP")) cmd->kind = CMD_STOP;
    else if (!strcmp(s, "STATUS")) cmd->kind = CMD_STATUS;
    else if (!strncmp(s, "SET ", 4u)) {
        cursor = s + 4;
        for (i = 0; i < 4u; ++i) if (!parse_integer(&cursor, &cmd->axis[i])) return;
        while (*cursor == ' ') ++cursor;
        if (*cursor == '\0') cmd->kind = CMD_SET;
    }
}

int Protocol_Feed(Protocol *p, uint8_t byte, uint32_t now, Command *cmd)
{
    uint32_t i;
    uint16_t raw;
    uint8_t check = 0u;
    memset(cmd, 0, sizeof(*cmd));
    cmd->kind = CMD_ERROR;
    p->last_byte_ms = now;
    if (p->bin_used) {
        p->bin[p->bin_used++] = byte;
        if (p->bin_used == 2u && byte != 0x55u) {
            p->bin_used = byte == 0xAAu ? 1u : 0u;
            return 0;
        }
        if (p->bin_used == 4u) {
            if (p->bin[2] != 1u || (byte != 4u && byte != 8u)) {
                p->bin_used = 0u;
                return 1;
            }
            p->bin_total = (uint8_t)(byte + 5u);
        }
        if (p->bin_used >= 5u && p->bin_used == p->bin_total) {
            for (i = 2u; i < (uint32_t)p->bin_total-1u; ++i) check ^= p->bin[i];
            p->bin_used = 0u;
            if (check != byte) return 1;
            cmd->binary_len = p->bin[3];
            for (i = 0; i < (uint32_t)cmd->binary_len/2u; ++i) {
                raw = (uint16_t)((uint16_t)p->bin[4u+2u*i] | ((uint16_t)p->bin[5u+2u*i] << 8));
                cmd->axis[i] = raw < 32768u ? (int16_t)raw : (int16_t)((int32_t)raw - 65536);
                if (cmd->axis[i] < -1000 || cmd->axis[i] > 1000) return 1;
            }
            cmd->kind = CMD_SET;
            return 1;
        }
        return 0;
    }
    if (!p->used && !p->discard && byte == 0xAAu) {
        p->bin[0] = byte;
        p->bin_used = 1u;
        p->bin_total = 0u;
        return 0;
    }
    if (byte == '\r' || byte == '\n') {
        if (!p->used && !p->discard) return 0;
        if (!p->discard) {
            p->line[p->used] = '\0';
            parse_line(p->line, cmd);
        }
        p->used = p->discard = 0u;
        return 1;
    }
    if (p->discard) return 0;
    if (byte < 32u || byte > 126u || p->used >= sizeof(p->line)-1u) {
        p->used = 0u;
        p->discard = 1u;
        return 1;
    }
    p->line[p->used++] = (char)byte;
    return 0;
}
