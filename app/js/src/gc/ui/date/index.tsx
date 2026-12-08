import * as React from 'react';

import * as base from '../base';
import * as util from '../util';

import {Touchable} from '../button';
import {Cell, Row} from '../layout';


// like en_US but with Monday=0

const DEFAULT_DATE_FORMAT = {
    dateFormatLong: 'yyyy-MM-dd',
    dateFormatMedium: 'yyyy-MM-dd',
    dateFormatShort: 'yyyy-MM-dd',
    dayNamesLong: 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split(' '),
    dayNamesShort: 'Mo Tu We Th Fr Sa Su'.split(' '),
    dayNamesNarrow: 'M T W T F S S'.split(' '),
    firstWeekDay: 0,
    monthNamesLong: 'January February March April May June July August September October November December'.split(' '),
    monthNamesShort: 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' '),
    monthNamesNarrow: 'J F M A M J J A S O N D'.split(' '),
};

interface DateInputProps extends base.InputProps<string> {
    minValue?: string;
    maxValue?: string;
    withClear?: boolean;
    whenEntered?: (value: string) => void;
    locale?: util.Locale;
}

interface DateInputState extends base.ControlState {
    text: string | null;
}

export class DateInput extends base.Control<DateInputProps, DateInputState> {
    constructor(props) {
        super(props);
        this.state.text = null;
    }

    render() {
        let dmy = util.iso2dmy(this.props.value),
            lo = this.locale(),
            text = this.state.text;

        if (text === null) {
            text = dmy ? util.formatDate(dmy, this.displayFormat(), lo) : '';
        }

        let inputProps = {
            className: 'uiRawInput',
            disabled: this.props.disabled,
            onClick: e => this.setOpen(true),
            onChange: e => this.onChange(e),
            onKeyDown: e => this.onKeyDown(e),
            placeholder: this.props.placeholder || '',
            ref: this.focusRef,
            tabIndex: 0,
            title: this.props.tooltip || '',
            type: 'text',
            value: text,
        };

        let cursor = this.state.text === null ? this.props.value : this.parse(this.state.text);


        return <base.Content of={this} withClass="uiDateInput">
            <base.Box>
                <input {...inputProps}/>
                <Cell flex/>
                {this.props.withClear && <Cell><Touchable
                    className={'uiClearButton' + (util.empty(this.props.value) ? ' isHidden' : '')}
                    whenTouched={() => this.clear()}/></Cell>
                }
                <Touchable
                    className="uiDateInputCalendarButton"
                    whenTouched={() => this.toggle()}/>
            </base.Box>
            <base.DropDown>
                <DateDropDown
                    value={this.props.value}
                    cursor={cursor}
                    locale={lo}
                    focusRef={this.focusRef}
                    minValue={this.minValue()}
                    maxValue={this.maxValue()}
                    whenChanged={v => this.whenDropDownChanged(v)}
                />
            </base.DropDown>
        </base.Content>
    }

    protected locale(): util.Locale {
        return this.props.locale || (DEFAULT_DATE_FORMAT as util.Locale);
    }

    protected displayFormat(): string {
        return this.locale().dateFormatShort.replace(/y+/, 'yyyy');
    }

    protected minValue(): string {
        return this.props.minValue || '0000-00-00';
    }

    protected maxValue(): string {
        return this.props.maxValue || '9999-99-99';
    }

    protected parse(text: string): string | null {
        let s = text.trim();
        let m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/);
        let d, mo, y;

        if (m) {
            y = m[1];
            mo = m[2];
            d = m[3];
        } else {
            let parts = s.split(/\D+/).filter(p => p.length > 0);
            if (parts.length !== 3) {
                return null;
            }
            let fmt = this.displayFormat();
            let order = [
                ['d', fmt.indexOf('d')],
                ['M', fmt.indexOf('M')],
                ['y', fmt.indexOf('y')],
            ].sort((a: any, b: any) => a[1] - b[1]);
            let vals = {};
            for (let i = 0; i < 3; i++) {
                vals[order[i][0]] = parts[i];
            }
            d = vals['d'];
            mo = vals['M'];
            y = vals['y'];
            if (y.length <= 2) {
                y = String(2000 + Number(y));
            } else if (y.length !== 4) {
                return null;
            }
        }

        let dmy = {d: Number(d), m: Number(mo), y: Number(y)};
        let date = new Date(dmy.y, dmy.m - 1, dmy.d, 12, 0);
        if (date.getFullYear() !== dmy.y || date.getMonth() !== dmy.m - 1 || date.getDate() !== dmy.d) {
            return null;
        }

        let iso = util.dmy2iso(dmy);
        if (iso < this.minValue() || iso > this.maxValue()) {
            return null;
        }
        return iso;
    }

    protected commit(): string | null {
        let text = this.state.text;
        if (text === null) {
            return null;
        }

        this.setState({text: null});

        let iso = text.trim() === '' ? '' : this.parse(text);
        if (iso === null) {
            return null;
        }
        if (iso !== this.props.value && this.props.whenChanged) {
            this.props.whenChanged(iso);
        }
        return iso;
    }

    protected whenFocusChanged(on) {
        if (!on) {
            this.commit();
        }
    }

    protected whenDropDownChanged(v: string) {
        this.setState({text: null});
        if (this.props.whenChanged)
            this.props.whenChanged(v);
    }

    protected onChange(e: React.SyntheticEvent<HTMLInputElement>) {
        this.setState({text: e.currentTarget.value});
    }

    protected onKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
        if (e.key === 'Enter') {
            let iso = this.commit();
            this.setOpen(false);
            if (this.props.whenEntered)
                this.props.whenEntered(iso === null ? this.props.value : iso);
        }
        if (e.key === 'Escape') {
            this.setState({text: null});
            this.setOpen(false);
        }
    }

    protected clear() {
        this.grabFocus();
        this.setState({text: null});
        if (this.props.whenChanged)
            this.props.whenChanged('');
    }

    protected toggle() {
        this.grabFocus();
        this.toggleOpen();
    }
}


interface DateDropDownProps extends base.ControlProps {
    value: string;
    cursor: string | null;
    locale: util.Locale;
    minValue: string;
    maxValue: string;
    whenChanged: (value: string) => void;
}

interface DateDropDownState extends base.ControlState {
    dmy: util.DMY;
}


class DateDropDown extends base.Control<DateDropDownProps, DateDropDownState> {
    constructor(props) {
        super(props);
        this.state.dmy = util.iso2dmy(this.props.value) || util.date2dmy(new Date());
    }

    componentDidUpdate(prevProps: DateDropDownProps) {
        if (this.props.cursor !== prevProps.cursor) {
            let dmy = util.iso2dmy(this.props.cursor);
            if (dmy) {
                this.setState({dmy});
            }
        }
    }

    render() {
        return <div className="uiDropDownContent">
            <Row className="uiDateInputCalendarHead">
                <Cell>
                    <Touchable className="uiLeftButton" whenTouched={() => this.update('m-1')}/>
                </Cell>
                <Cell>
                    {this.props.locale.monthNamesShort[this.state.dmy.m - 1]}
                </Cell>
                <Cell>
                    <Touchable className="uiRightButton" whenTouched={() => this.update('m+1')}/>
                </Cell>
                <Cell flex/>
                <Cell>
                    <Touchable className="uiLeftButton" whenTouched={() => this.update('y-1')}/>
                </Cell>
                <Cell>
                    {this.state.dmy.y}
                </Cell>
                <Cell>
                    <Touchable className="uiRightButton" whenTouched={() => this.update('y+1')}/>
                </Cell>
            </Row>
            <Row>
                <Cell flex>
                    <table className="uiDateInputCalendarTable">
                        <tbody>{this.table()}</tbody>
                    </table>
                </Cell>
            </Row>
        </div>
    }

    protected table() {
        let dmy = this.state.dmy,
            today = util.date2iso(),
            mat = calendarMatrix(dmy, this.props.locale.firstWeekDay),
            table = [];

        for (let r = 0; r < mat.length; r++) {
            let row = [];
            for (let c = 0; c < 7; c++) {
                row.push(this.tableCell(c, mat[r][c], today))
            }
            table.push(<tr key={r}>{row}</tr>)
        }
        return table;
    }

    protected tableCell(c, v, today) {
        if (!v) {
            return <td key={c}/>;
        }

        let [day, iso] = v;

        let ok = this.props.minValue <= iso && iso <= this.props.maxValue;

        let cls = util.className(
            'hasContent',
            !ok && 'isDisabled',
            (iso === today) && 'uiDateInputIsToday',
            (iso === this.props.value) && 'isSelected',
        );

        if (!ok) {
            return <td className={cls} key={c}>{day}</td>;
        }

        return <td className={cls} key={c}>
            <Touchable whenTouched={() => this.props.whenChanged(iso)}>
                {day}
            </Touchable>
        </td>
    }

    protected update(opt) {
        let dmy = {...this.state.dmy};

        this.grabFocus();

        switch (opt) {
            case 'm-1':
                if (dmy.m === 1) {
                    dmy.m = 12;
                    dmy.y--;
                } else {
                    dmy.m--;
                }
                break;
            case 'm+1':
                if (dmy.m === 12) {
                    dmy.m = 1;
                    dmy.y++;
                } else {
                    dmy.m++;
                }
                break;
            case 'y-1':
                dmy.y--;
                break;
            case 'y+1':
                dmy.y++;
                break;

        }

        this.setState({...this.state, dmy});
    }
}

function calendarMatrix(dmy, firstWeekDay) {
    let date = new Date(dmy.y, dmy.m - 1, 1, 12, 0);
    let mat = [];
    let r = -1;

    for (let d = 1; d <= 31; d++) {
        date.setDate(d);
        if (date.getMonth() !== dmy.m - 1)
            break;
        let c = date.getDay() - firstWeekDay - 1;
        if (c < 0)
            c += 7;
        if (r < 0 || c === 0) {
            mat.push([]);
            r++;
        }
        let iso = util.dmy2iso({d, m: dmy.m, y: dmy.y})
        mat[r][c] = [d, iso];
    }

    return mat;
}

