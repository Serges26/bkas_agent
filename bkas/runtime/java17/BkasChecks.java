import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

public final class BkasChecks {
    private static void equal(Object expected, Object actual) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError();
        }
    }

    private static void expects(Class<? extends RuntimeException> type, Runnable action) {
        try {
            action.run();
        } catch (RuntimeException error) {
            if (type.isInstance(error)) {
                return;
            }
            throw error;
        }
        throw new AssertionError();
    }

    private static void inputValidation() {
        Arrays.<List<Long>>asList(null, Arrays.asList(6L, null, -4L)).forEach(input -> {
            expects(IllegalArgumentException.class, () -> __SUBJECT__.total(input));
            expects(IllegalArgumentException.class, () -> __SUBJECT__.max(input));
            expects(IllegalArgumentException.class, () -> __SUBJECT__.min(input));
            expects(IllegalArgumentException.class, () -> __SUBJECT__.countAbove(input, 0));
            expects(IllegalArgumentException.class, () -> __SUBJECT__.incomes(input));
        });
    }

    private static void total() {
        equal(0L, __SUBJECT__.total(List.of()));
        equal(0L, __SUBJECT__.total(List.of(300L, -240L, -60L)));
        equal(-200L, __SUBJECT__.total(List.of(5L, -205L, 0L)));
        equal(Long.MAX_VALUE, __SUBJECT__.total(List.of(Long.MAX_VALUE, -10L, 10L)));
        equal(Long.MIN_VALUE, __SUBJECT__.total(List.of(Long.MIN_VALUE, 5L, -5L)));
    }

    private static void overflow() {
        expects(ArithmeticException.class, () -> __SUBJECT__.total(List.of(Long.MAX_VALUE, 1L)));
        expects(ArithmeticException.class, () -> __SUBJECT__.total(List.of(Long.MIN_VALUE, -1L)));
        expects(ArithmeticException.class, () -> __SUBJECT__.total(List.of(Long.MAX_VALUE, 1L, -1L)));
        expects(ArithmeticException.class, () -> __SUBJECT__.total(List.of(Long.MIN_VALUE, -1L, 1L)));
    }

    private static void extrema() {
        equal(-3L, __SUBJECT__.max(List.of(-4L, -9L, -3L)));
        equal(12L, __SUBJECT__.min(List.of(15L, 12L, 18L)));
        equal(Long.MAX_VALUE, __SUBJECT__.max(List.of(Long.MIN_VALUE, Long.MAX_VALUE)));
        equal(Long.MIN_VALUE, __SUBJECT__.min(List.of(Long.MAX_VALUE, Long.MIN_VALUE)));
        equal(8L, __SUBJECT__.min(List.of(8L)));
        equal(8L, __SUBJECT__.max(List.of(8L)));
        expects(IllegalArgumentException.class, () -> __SUBJECT__.max(List.of()));
        expects(IllegalArgumentException.class, () -> __SUBJECT__.min(List.of()));
    }

    private static void counts() {
        equal(2, __SUBJECT__.countAbove(List.of(-10L, -5L, -5L, 0L, 15L), -5L));
        equal(0, __SUBJECT__.countAbove(List.of(), 0L));
        equal(0, __SUBJECT__.countAbove(List.of(Long.MAX_VALUE), Long.MAX_VALUE));
        equal(1, __SUBJECT__.countAbove(List.of(Long.MIN_VALUE, Long.MAX_VALUE), Long.MIN_VALUE));
    }

    private static void lists() {
        var amounts = new ArrayList<>(List.of(5L, -7L, 0L, 4L, 5L));
        var before = List.copyOf(amounts);
        __SUBJECT__.total(amounts);
        __SUBJECT__.max(amounts);
        __SUBJECT__.min(amounts);
        __SUBJECT__.countAbove(amounts, 3L);
        equal(before, amounts);
        var income = __SUBJECT__.incomes(amounts);
        equal(List.of(5L, 4L, 5L), income);
        if (income == amounts) {
            throw new AssertionError();
        }
        income.set(0, 100L);
        income.add(10L);
        equal(before, amounts);
        var empty = __SUBJECT__.incomes(List.of(-10L, 0L));
        equal(List.of(), empty);
        empty.add(3L);
        equal(List.of(3L), __SUBJECT__.incomes(List.of(-10L, 3L, 0L)));
    }

    private static void currency() {
        equal("1234,56", __SUBJECT__.formatRub(123456L));
        equal("0,05", __SUBJECT__.formatRub(5L));
        equal("0,00", __SUBJECT__.formatRub(0L));
        equal("-0,01", __SUBJECT__.formatRub(-1L));
        equal("-1,50", __SUBJECT__.formatRub(-150L));
    }

    private static void currencyExtremes() {
        equal("92233720368547758,07", __SUBJECT__.formatRub(Long.MAX_VALUE));
        equal("-92233720368547758,08", __SUBJECT__.formatRub(Long.MIN_VALUE));
        equal("90071992547409,93", __SUBJECT__.formatRub(9007199254740993L));
    }

    private static void api() throws ReflectiveOperationException {
        Class<?> type = __SUBJECT__.class;
        equal(Modifier.PUBLIC | Modifier.FINAL, type.getModifiers());
        signature(type, "total", long.class, List.class);
        signature(type, "max", long.class, List.class);
        signature(type, "min", long.class, List.class);
        signature(type, "countAbove", int.class, List.class, long.class);
        signature(type, "incomes", List.class, List.class);
        signature(type, "formatRub", String.class, long.class);
    }

    private static void signature(Class<?> type, String name, Class<?> result, Class<?>... parameters)
        throws ReflectiveOperationException {
        Method method = type.getDeclaredMethod(name, parameters);
        equal(Modifier.PUBLIC | Modifier.STATIC, method.getModifiers());
        equal(result, method.getReturnType());
        if (parameters[0] == List.class) {
            equal("java.util.List<java.lang.Long>", method.getGenericParameterTypes()[0].getTypeName());
        }
        if (result == List.class) {
            equal("java.util.List<java.lang.Long>", method.getGenericReturnType().getTypeName());
        }
    }

    public static void main(String[] args) throws ReflectiveOperationException {
        try {
            switch (args[0]) {
                case "total" -> total();
                case "overflow" -> overflow();
                case "extrema" -> extrema();
                case "count_above" -> counts();
                case "incomes" -> lists();
                case "format_rub" -> currency();
                case "format_extremes" -> currencyExtremes();
                case "rejects_null" -> inputValidation();
                case "public_api" -> api();
                default -> throw new IllegalArgumentException("Unknown check");
            }
        } catch (RuntimeException | AssertionError failed) {
            System.exit(3);
        }
        System.out.println(args[1]);
    }
}
