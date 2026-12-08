"""Modular arithmetic operators: ``ModAdd``, ``ModMul``, and ``ConstantAdd``.

Support a word-size (2^n) modulus or an explicit non-power-of-two modulus, with python/C/Verilog
code generation. ``ModAdd`` also builds SAT/MILP differential/linear/two-subset integral models (with
carry/weight dummies).
"""

from operators.operators import BinaryOperator, UnaryOperator, RaiseExceptionVersionNotExisting, raise_unknown_implementation_type, raise_unknown_model_type
from tools.operator_constraints import binary_declaration, gen_or_constraints, gen_integral_copy_xor_constraints


def _word_mask(bitsize):
    return hex(2**bitsize - 1)


def _uses_word_mask(modulo, bitsize):
    return modulo is None or modulo == 2**bitsize


def _modular_expression(left, right, operator, modulo, bitsize):
    expr = f"({left} {operator} {right})"
    if _uses_word_mask(modulo, bitsize):
        return f"{expr} & {_word_mask(bitsize)}"
    return f"{expr} % {modulo}"


class ModAdd(BinaryOperator):
    """Modular addition of the two input variables into the output.

    ``modulo`` optionally sets the modulus; by default it uses 2^bitsize.
    """

    SUPPORTED_MODEL_VERSIONS = {
        "sat":  ("XORDIFF", "LINEAR", "INTEGRAL_TWOSUBSET"),
        "milp": ("XORDIFF", "XORDIFF_1", "XORDIFF_2", "XORDIFF_3", "LINEAR", "INTEGRAL_TWOSUBSET"),
    }

    def __init__(self, input_vars, output_vars, modulo = None, ID = None):
        super().__init__(input_vars, output_vars, ID = ID)
        self.modulo = modulo

    def generate_implementation(self, implementation_type='python', unroll=False):
        self.check_supported_implementation(implementation_type)
        var_out = self.get_var_ID('out', 0, unroll)
        var_in1 = self.get_var_ID('in', 0, unroll)
        var_in2 = self.get_var_ID('in', 1, unroll)
        bitsize = self.input_vars[0].bitsize
        expr = _modular_expression(var_in1, var_in2, "+", self.modulo, bitsize)
        if implementation_type == 'python':
            return [f"{var_out} = {expr}"]
        elif implementation_type == 'c':
            return [f"{var_out} = {expr};"]
        elif implementation_type == 'verilog':
            if self.modulo == None: return ["assign " + var_out + ' = ' + var_in1 + ' + ' + var_in2 + ";"]
            else:
                raise NotImplementedError(f"{self.__class__.__name__}: non-power-of-two modulo is not handled for verilog")
        else:
            raise_unknown_implementation_type(self.__class__.__name__, implementation_type)

    def generate_model(self, model_type='sat'):
        self.check_supported_model_version(model_type)
        model_list = []
        if model_type == 'sat':
            if self.model_version in [self.__class__.__name__ + "_XORDIFF"]: # Reference: [1] Nicky Mouha and Bart Preneel. Towards finding optimal differential charac- teristics for ARX. [2] Ling Sun, Wei Wang, and Meiqin Wang. Accelerating the search of differential and linear characteristics with the SAT method
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                n = self.input_vars[0].bitsize
                var_p = [self.ID + '_p_' + str(i) for i in range(n - 1)]
                # Difference propagations constraints
                for i in range(n - 1):
                    a, b, c = var_in1[i], var_in2[i], var_out[i]
                    a1, b1, c1 = var_in1[i + 1], var_in2[i + 1], var_out[i + 1]
                    model_list += [f"{a} {b} -{c} {a1} {b1} {c1}",
                                   f"{a} -{b} {c} {a1} {b1} {c1}",
                                   f"-{a} {b} {c} {a1} {b1} {c1}",
                                   f"-{a} -{b} -{c} {a1} {b1} {c1}",
                                   f"{a} {b} {c} -{a1} -{b1} -{c1}",
                                   f"{a} -{b} -{c} -{a1} -{b1} -{c1}",
                                   f"-{a} {b} -{c} -{a1} -{b1} -{c1}",
                                   f"-{a} -{b} {c} -{a1} -{b1} -{c1}"]
                # Last bit constraints
                a, b, c = var_in1[-1], var_in2[-1], var_out[-1]
                model_list += [f"{a} {b} -{c}", f"{a} -{b} {c}", f"-{a} {b} {c}", f"-{a} -{b} -{c}"]
                # Weight constraints
                for i in range(n - 1):
                    a, b, c, w = var_in1[i + 1], var_in2[i + 1], var_out[i + 1], var_p[i]
                    model_list += [f"-{a} {c} {w}", f"{b} -{c} {w}", f"{a} -{b} {w}", f"{a} {b} {c} -{w}", f"-{a} -{b} -{c} -{w}"]
                self.weight = var_p
                return model_list
            # Modeling for linear cryptanalysis
            elif self.model_version == self.__class__.__name__ + "_LINEAR": # Reference: Yunwen Liu, Qingju Wang, and Vincent Rijmen. Automatic Search of Linear Trails in ARX with Applications to SPECK and Chaskey.
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                n = self.input_vars[0].bitsize
                var_p = [self.ID + '_p_' + str(i) for i in range(n)]
                model_list = [f'-{var_p[0]}']
                if n > 1:
                    a, b, c, d = var_in1[0], var_in2[0], var_out[0], var_p[1]
                    model_list += [f'{a} {b} {c} -{d}',
                                f'{a} {b} -{c} {d}',
                                f'{a} -{b} {c} {d}',
                                f'-{a} {b} {c} {d}',
                                f'-{a} -{b} -{c} {d}',
                                f'-{a} {b} -{c} -{d}',
                                f'-{a} -{b} {c} -{d}',
                                f'{a} -{b} -{c} -{d}']
                for i in range(n-2):
                    a, b, c, d, e = var_in1[i+1], var_in2[i+1], var_out[i+1], var_p[i+1], var_p[i+2]
                    model_list += [f'-{a} {b} {c} {d} {e}',
                                   f'{a} -{b} {c} {d} {e}',
                                   f'{a} {b} -{c} {d} {e}',
                                   f'{a} {b} {c} -{d} {e}',
                                   f'{a} {b} {c} {d} -{e}',
                                   f'-{a} -{b} -{c} {d} {e}',
                                   f'-{a} -{b} {c} -{d} {e}',
                                   f'-{a} -{b} {c} {d} -{e}',
                                   f'-{a} {b} -{c} -{d} {e}',
                                   f'-{a} {b} -{c} {d} -{e}',
                                   f'-{a} {b} {c} -{d} -{e}',
                                   f'{a} -{b} -{c} -{d} {e}',
                                   f'{a} -{b} -{c} {d} -{e}',
                                   f'{a} -{b} {c} -{d} -{e}',
                                   f'{a} {b} -{c} -{d} -{e}',
                                   f'-{a} -{b} -{c} -{d} -{e}']
                for i in range(self.input_vars[0].bitsize):
                    a, b, c, d = var_in1[i], var_in2[i], var_out[i], var_p[i]
                    model_list += [f'{a} -{c} {d}', f'-{a} {c} {d}', f'{b} -{c} {d}', f'-{b} {c} {d}']
                self.weight = var_p
                return model_list
            elif self.model_version == self.__class__.__name__ + "_INTEGRAL_TWOSUBSET":
                return self._generate_model_integral_twosubset(model_type)
            else: RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        elif model_type == 'milp':
            if self.model_version in [self.__class__.__name__ + "_XORDIFF"]: # Reference: Kai Fu, Meiqin Wang, Yinghua Guo, Siwei Sun, Lei Hu. MILP-Based Automatic Search Algorithms for Differential and Linear Trails for Speck
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                var_p, var_d = [self.ID + '_p_' + str(i) for i in range(self.input_vars[0].bitsize-1)], [self.ID + '_d']
                for i in range(self.input_vars[0].bitsize-1) :
                    b = [var_in1[i],var_in2[i],var_out[i]]
                    a = [var_in1[i+1],var_in2[i+1],var_out[i+1]]
                    model_list += [a[1]+' - '+a[2]+' + '+var_p[i]+' >= 0']
                    model_list += [a[0]+' - '+a[1]+' + '+var_p[i]+' >= 0']
                    model_list += [a[2]+' - '+a[0]+' + '+var_p[i]+' >= 0']
                    model_list += [a[0]+' + '+a[1]+' + '+a[2]+' + '+var_p[i]+' <= 3 ']
                    model_list += [a[0]+' + '+a[1]+' + '+a[2]+' - '+var_p[i]+' >= 0 ']
                    model_list += [b[0]+' + '+b[1]+' + '+b[2]+' + '+var_p[i]+' - '+a[1]+' >= 0 ']
                    model_list += [a[1]+' + '+b[0]+' - '+b[1]+' + '+b[2]+' + '+var_p[i]+' >= 0 ']
                    model_list += [a[1]+' - '+b[0]+' + '+b[1]+' + '+b[2]+' + '+var_p[i]+' >= 0 ']
                    model_list += [a[0]+' + '+b[0]+' + '+b[1]+' - '+b[2]+' + '+var_p[i]+' >= 0 ']
                    model_list += [a[2]+' - '+b[0]+' - '+b[1]+' - '+b[2]+' + '+var_p[i]+' >= -2 ']
                    model_list += [b[0]+' - '+a[1]+' - '+b[1]+' - '+b[2]+' + '+var_p[i]+' >= -2 ']
                    model_list += [b[1]+' - '+a[1]+' - '+b[0]+' - '+b[2]+' + '+var_p[i]+' >= -2 ']
                    model_list += [b[2]+' - '+a[1]+' - '+b[0]+' - '+b[1]+' + '+var_p[i]+' >= -2 ']
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' <= 2 ']
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' - 2 ' + var_d[0] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in1[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in2[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_out[-1] + ' >= 0 ']
                model_list.append(binary_declaration(var_in1, var_in2, var_out, var_p, var_d))
                self.weight = [" + ".join(var_p)]
                return model_list
            elif self.model_version == self.__class__.__name__ + "_XORDIFF_1": # Type 1 constraint using the Indicator constraint provided by Gurobi
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                var_p, var_d = [self.ID + '_p_' + str(i) for i in range(self.input_vars[0].bitsize-1)], [self.ID + '_d']
                for i in range(self.input_vars[0].bitsize-1) :
                    b = [var_in1[i],var_in2[i],var_out[i]]
                    a = [var_in1[i+1],var_in2[i+1],var_out[i+1]]
                    model_list += [f"{var_p[i]} = 0 -> {a[0]} - {a[1]} = 0", f"{var_p[i]} = 0 -> {a[0]} - {a[2]} = 0"]
                    model_list += [f"{var_p[i]} = 1 -> {a[0]} + {a[1]} + {a[2]} >= 1", f"{var_p[i]} = 1 -> {a[0]} + {a[1]} + {a[2]} <= 2"]
                    model_list += [b[0]+' + '+b[1]+' + '+b[2]+' + '+var_p[i]+' - '+a[1]+' >= 0 ']
                    model_list += [a[1]+' + '+b[0]+' - '+b[1]+' + '+b[2]+' + '+var_p[i]+' >= 0 ']
                    model_list += [a[1]+' - '+b[0]+' + '+b[1]+' + '+b[2]+' + '+var_p[i]+' >= 0 ']
                    model_list += [a[0]+' + '+b[0]+' + '+b[1]+' - '+b[2]+' + '+var_p[i]+' >= 0 ']
                    model_list += [a[2]+' - '+b[0]+' - '+b[1]+' - '+b[2]+' + '+var_p[i]+' >= -2 ']
                    model_list += [b[0]+' - '+a[1]+' - '+b[1]+' - '+b[2]+' + '+var_p[i]+' >= -2 ']
                    model_list += [b[1]+' - '+a[1]+' - '+b[0]+' - '+b[2]+' + '+var_p[i]+' >= -2 ']
                    model_list += [b[2]+' - '+a[1]+' - '+b[0]+' - '+b[1]+' + '+var_p[i]+' >= -2 ']
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' <= 2 ']
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' - 2 ' + var_d[0] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in1[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in2[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_out[-1] + ' >= 0 ']
                model_list.append(binary_declaration(var_in1, var_in2, var_out, var_p, var_d))
                self.weight = [" + ".join(var_p)]
                return model_list
            elif self.model_version == self.__class__.__name__ + "_XORDIFF_2": # Type 2 constraint using the Indicator constraint provided by Gurobi
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                var_p, var_d = [self.ID + '_p_' + str(i) for i in range(self.input_vars[0].bitsize-1)], [self.ID + '_d_' + str(i) for i in range(self.input_vars[0].bitsize)]
                for i in range(self.input_vars[0].bitsize-1) :
                    b = [var_in1[i],var_in2[i],var_out[i]]
                    a = [var_in1[i+1],var_in2[i+1],var_out[i+1]]
                    model_list += [a[1]+' - '+a[2]+' + '+var_p[i]+' >= 0']
                    model_list += [a[0]+' - '+a[1]+' + '+var_p[i]+' >= 0']
                    model_list += [a[2]+' - '+a[0]+' + '+var_p[i]+' >= 0']
                    model_list += [a[0]+' + '+a[1]+' + '+a[2]+' + '+var_p[i]+' <= 3 ']
                    model_list += [a[0]+' + '+a[1]+' + '+a[2]+' - '+var_p[i]+' >= 0 ']
                    model_list += [f"{var_p[i]} = 0 -> {b[0]} + {b[1]} + {b[2]} - {a[2]} - 2 {var_d[i+1]} = 0"]
                    model_list += [f"{var_p[i]} = 1 -> {var_d[i+1]} = 0"]
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' <= 2 ']
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' - 2 ' + var_d[0] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in1[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in2[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_out[-1] + ' >= 0 ']
                model_list.append(binary_declaration(var_in1, var_in2, var_out, var_p, var_d))
                self.weight = [" + ".join(var_p)]
                return model_list
            elif self.model_version == self.__class__.__name__ + "_XORDIFF_3": # Type 3 constraint using the Indicator constraint provided by Gurobi
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                var_p, var_d = [self.ID + '_p_' + str(i) for i in range(self.input_vars[0].bitsize-1)], [self.ID + '_d_' + str(i) for i in range(self.input_vars[0].bitsize)]
                for i in range(self.input_vars[0].bitsize-1) :
                    b = [var_in1[i],var_in2[i],var_out[i]]
                    a = [var_in1[i+1],var_in2[i+1],var_out[i+1]]
                    model_list += [f"{var_p[i]} = 0 -> {a[0]} - {a[1]} = 0", f"{var_p[i]} = 0 -> {a[0]} - {a[2]} = 0"]
                    model_list += [f"{var_p[i]} = 1 -> {a[0]} + {a[1]} + {a[2]} >= 1", f"{var_p[i]} = 1 -> {a[0]} + {a[1]} + {a[2]} <= 2"]
                    model_list += [f"{var_p[i]} = 0 -> {b[0]} + {b[1]} + {b[2]} - {a[2]} - 2 {var_d[i+1]} = 0"]
                    model_list += [f"{var_p[i]} = 1 -> {var_d[i+1]} = 0"]
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' <= 2 ']
                model_list += [var_in1[-1]+' + '+var_in2[-1]+' + '+var_out[-1] + ' - 2 ' + var_d[0] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in1[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_in2[-1] + ' >= 0 ']
                model_list += [var_d[0] + ' - ' + var_out[-1] + ' >= 0 ']
                model_list.append(binary_declaration(var_in1, var_in2, var_out, var_p, var_d))
                self.weight = [" + ".join(var_p)]
                return model_list
            # Modeling for linear cryptanalysis
            elif self.model_version == self.__class__.__name__ + "_LINEAR": # Reference: Kai Fu, Meiqin Wang, Yinghua Guo, Siwei Sun, Lei Hu. MILP-Based Automatic Search Algorithms for Differential and Linear Trails for Speck
                var_in1, var_in2, var_out = (self.get_var_model("in", 0),  self.get_var_model("in", 1), self.get_var_model("out", 0))
                var_p = [self.ID + '_p_' + str(i) for i in range(self.input_vars[0].bitsize+1)]
                model_list = [f'{var_p[0]} = 0']
                for i in range(self.input_vars[0].bitsize):
                    a = [var_out[i],var_in1[i],var_in2[i]]
                    model_list += [var_p[i]+' - '+a[0]+' - '+a[1]+' + '+a[2]+' + '+var_p[i+1]+' >= 0']
                    model_list += [var_p[i]+' + '+a[0]+' + '+a[1]+' - '+a[2]+' - '+var_p[i+1]+' >= 0']
                    model_list += [var_p[i]+' + '+a[0]+' - '+a[1]+' - '+a[2]+' + '+var_p[i+1]+' >= 0']
                    model_list += [var_p[i]+' - '+a[0]+' + '+a[1]+' - '+a[2]+' + '+var_p[i+1]+' >= 0']
                    model_list += [var_p[i]+' + '+a[0]+' - '+a[1]+' + '+a[2]+' - '+var_p[i+1]+' >= 0']
                    model_list += [var_p[i]+' - '+a[0]+' + '+a[1]+' + '+a[2]+' - '+var_p[i+1]+' >= 0']
                    model_list += [a[0]+' - '+var_p[i]+' + '+a[1]+' + '+a[2]+' + '+var_p[i+1]+' >= 0']
                    model_list += [var_p[i]+' + '+a[0]+' + '+a[1]+' + '+a[2]+' + '+var_p[i+1]+' <= 4']
                model_list.append(binary_declaration(var_in1, var_in2, var_out, var_p))
                self.weight = [" + ".join(var_p[:self.input_vars[0].bitsize])]
                return model_list
            elif self.model_version == self.__class__.__name__ + "_INTEGRAL_TWOSUBSET":
                return self._generate_model_integral_twosubset(model_type)
            else:
                RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        elif model_type == 'cp': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        else:
            raise_unknown_model_type(self.__class__.__name__, model_type)

    def _generate_model_integral_twosubset(self, model_type):
        """Two-subset integral (division-property) model for the modular addition.

        z_i = x_i xor y_i xor c_i with c_{n-1} = 0 and c_i = x_{i+1}y_{i+1} xor (x_{i+1} xor y_{i+1})c_{i+1},
        decomposed into COPY, AND and XOR; bit 0 is the MSB, so c_{n-1} is the carry into the LSB.

        Reference: Ling Sun, Wei Wang, Ru Liu, Meiqin Wang. MILP-Aided Bit-Based Division Property for ARX-Based Block
        Cipher (ePrint 2016/1101). Ling Sun, Wei Wang, Meiqin Wang. Automatic Search of Bit-Based Division Property for
        ARX Ciphers and Word-Based Division Property (ePrint 2017/860), Model 4.
        """
        model_list = []
        var_in1, var_in2, var_out = (self.get_var_model("in", 0), self.get_var_model("in", 1), self.get_var_model("out", 0))
        n = self.input_vars[0].bitsize
        var_aux = [self.ID + '_integral_' + str(i) for i in range(12 * n - 19)] if n > 1 else []

        if n == 1:
            model_list += gen_integral_copy_xor_constraints(var_out[0], [var_in1[0], var_in2[0]], model_type)
        else:
            carry = {}
            aux_index = 0
            i = n - 1
            x_z, x_c, y_z, y_c, carry[i - 1] = var_aux[aux_index:aux_index + 5]
            aux_index += 5
            model_list += gen_integral_copy_xor_constraints(var_in1[i], [x_z, x_c], model_type)
            model_list += gen_integral_copy_xor_constraints(var_in2[i], [y_z, y_c], model_type)
            model_list += gen_integral_copy_xor_constraints(var_out[i], [x_z, y_z], model_type)
            model_list += gen_or_constraints(x_c, y_c, carry[i - 1], model_type)

            for i in range(n - 2, 0, -1):
                x_z, x_and, x_xor, y_z, y_and, y_xor = var_aux[aux_index:aux_index + 6]
                c_z, c_and, xy_and, xy_xor, carry_and, carry[i - 1] = var_aux[aux_index + 6:aux_index + 12]
                aux_index += 12
                model_list += gen_integral_copy_xor_constraints(var_in1[i], [x_z, x_and, x_xor], model_type)
                model_list += gen_integral_copy_xor_constraints(var_in2[i], [y_z, y_and, y_xor], model_type)
                model_list += gen_integral_copy_xor_constraints(carry[i], [c_z, c_and], model_type)
                model_list += gen_integral_copy_xor_constraints(var_out[i], [x_z, y_z, c_z], model_type)
                model_list += gen_or_constraints(x_and, y_and, xy_and, model_type)
                model_list += gen_integral_copy_xor_constraints(xy_xor, [x_xor, y_xor], model_type)
                model_list += gen_or_constraints(xy_xor, c_and, carry_and, model_type)
                model_list += gen_integral_copy_xor_constraints(carry[i - 1], [xy_and, carry_and], model_type)

            model_list += gen_integral_copy_xor_constraints(var_out[0], [var_in1[0], var_in2[0], carry[0]], model_type)

        if model_type == 'milp':
            model_list.append(binary_declaration(var_in1, var_in2, var_out, var_aux))
        self.weight = []
        return model_list


class ModMul(BinaryOperator):
    """Modular multiplication of the two input variables into the output.

    ``modulo`` optionally sets the modulus; by default it uses 2^bitsize.
    """

    SUPPORTED_MODEL_VERSIONS = {"sat": (), "milp": ()}

    def __init__(self, input_vars, output_vars, modulo = None, ID = None):
        super().__init__(input_vars, output_vars, ID = ID )
        self.modulo = modulo

    def generate_implementation(self, implementation_type='python', unroll=False):
        var_out = self.get_var_ID('out', 0, unroll)
        var_in1 = self.get_var_ID('in', 0, unroll)
        var_in2 = self.get_var_ID('in', 1, unroll)
        bitsize = self.input_vars[0].bitsize
        expr = _modular_expression(var_in1, var_in2, "*", self.modulo, bitsize)
        if implementation_type == 'python':
            return [f"{var_out} = {expr}"]
        elif implementation_type == 'c':
            if self.modulo == None: return [var_out + ' = ' + var_in1 + ' * ' + var_in2 + ';']
            else:
                return [f"{var_out} = {expr};"]
        elif implementation_type == 'verilog':
            raise NotImplementedError(f"{self.__class__.__name__}: multiplication is not handled for verilog")
        else:
            raise_unknown_implementation_type(self.__class__.__name__, implementation_type)

    def generate_model(self, model_type='sat', unroll=True):
        if model_type == 'sat': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        elif model_type == 'milp': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        elif model_type == 'cp': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        else:
            raise_unknown_model_type(self.__class__.__name__, model_type)


class ConstantAdd(UnaryOperator):
    """Add a round constant to the input variable via modular addition.

    ``modulo`` optionally sets the modulus; by default it uses 2^bitsize.
    """

    SUPPORTED_MODEL_VERSIONS = {"sat": (), "milp": ()}

    def __init__(self, input_vars, output_vars, constant_table, round = 0, index = 0, modulo = None, ID = None, table_name = "RC"):
        super().__init__(input_vars, output_vars, ID = ID)
        self.modulo = modulo
        self.table = constant_table
        self.table_r, self.table_i = round, index
        self.table_name = table_name

    def get_header_ID(self):
        return [self.__class__.__name__, self.model_version, self.table_name]

    def generate_implementation(self, implementation_type='python', unroll=False):
        if unroll==True: my_constant=hex(self.table[self.table_r-1][self.table_i])
        else: my_constant=f"{self.table_name}[i][{self.table_i}]"
        var_out = self.get_var_ID('out', 0, unroll)
        var_in = self.get_var_ID('in', 0, unroll)
        bitsize = self.input_vars[0].bitsize
        expr = _modular_expression(var_in, my_constant, "+", self.modulo, bitsize)
        if implementation_type == 'python':
            return [f"{var_out} = {expr}"]
        elif implementation_type == 'c':
            if self.modulo == None: return [var_out + ' = ' + var_in + ' + ' + my_constant + ';']
            else:
                return [f"{var_out} = {expr};"]
        elif implementation_type == 'verilog':
            if self.modulo == None: return ["assign " + var_out + ' = ' + var_in + ' + ' + my_constant + ';']
            else:
                return [f"assign {var_out} = {expr};"]
        else:
            raise_unknown_implementation_type(self.__class__.__name__, implementation_type)

    def generate_implementation_header(self, implementation_type='python'):
        name = self.table_name
        if implementation_type == 'python':
            return [f"#Constraints List\n{name}={self.table}"]
        elif implementation_type == 'c':
            bit_size = max(max(row) for row in self.table).bit_length()
            var_def_c = 'uint8_t' if bit_size <= 8 else "uint32_t" if bit_size <= 32 else "uint64_t" if bit_size <= 64 else "uint128_t"
            return [f"// Constraints List\n{var_def_c} {name}[][{len(self.table[0])}] = {{\n    " + ", ".join("{ " + ", ".join(map(str, row)) + " }" for row in self.table) + "\n};"]
        elif implementation_type == 'verilog':
            bit_size = max(max(row) for row in self.table).bit_length()
            return [f"// Constraints List\nreg [{bit_size-1}:0] {name} [0:{len(self.table)-1}][0:{len(self.table[0])-1}];", "initial begin"] + [f"    {name}[{i}][{j}] = {bit_size}'h{self.table[i][j]:X};" for i in range(len(self.table)) for j in range(len(self.table[0]))] + ["end"]
        else: return None

    def generate_model(self, model_type='sat'):
        if model_type == 'sat': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        elif model_type == 'milp': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        elif model_type == 'cp': RaiseExceptionVersionNotExisting(self.__class__.__name__, self.model_version, model_type)
        else:
            raise_unknown_model_type(self.__class__.__name__, model_type)
