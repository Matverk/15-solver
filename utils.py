import defines as ud


def dirstr2int(s_kw):
    """Преобразует ключевую строку направления в целое число"""
    if s_kw == ud.UP_KW:
        return ud.UP_IVAL
    elif s_kw == ud.DOWN_KW:
        return ud.DOWN_IVAL
    elif s_kw == ud.LEFT_KW:
        return ud.LEFT_IVAL
    else:
        return ud.RIGHT_IVAL
